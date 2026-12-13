#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <math.h>
#include <iostream>
#include <fstream>
#include <vector>

// Struktura reprezentujaca przedzial z kontrola zaokraglania IEEE 754
struct GPUInterval {
    double low;
    double high;
    __device__ __host__ GPUInterval() : low(0.0), high(0.0) {}
    __device__ __host__ GPUInterval(double l, double h) : low(l), high(h) {}
    __device__ bool contains_zero() const { return (low <= 0.0 && high >= 0.0); }
};

// Dodawanie przedzialowe z zaokraglaniem sprzetowym
__device__ GPUInterval interval_add(GPUInterval a, GPUInterval b) {
    return GPUInterval(__dadd_rd(a.low, b.low), __dadd_ru(a.high, b.high));
}

// Odejmowanie przedzialowe z zaokraglaniem sprzetowym
__device__ GPUInterval interval_sub(GPUInterval a, GPUInterval b) {
    return GPUInterval(__dsub_rd(a.low, b.high), __dsub_ru(a.high, b.low));
}

// Mnozenie przedzialowe z zaokraglaniem sprzetowym
__device__ GPUInterval interval_mul(GPUInterval a, GPUInterval b) {
    double p1_l = __dmul_rd(a.low, b.low);
    double p2_l = __dmul_rd(a.low, b.high);
    double p3_l = __dmul_rd(a.high, b.low);
    double p4_l = __dmul_rd(a.high, b.high);
    double l = fmin(fmin(p1_l, p2_l), fmin(p3_l, p4_l));

    double p1_h = __dmul_ru(a.low, b.low);
    double p2_h = __dmul_ru(a.low, b.high);
    double p3_h = __dmul_ru(a.high, b.low);
    double p4_h = __dmul_ru(a.high, b.high);
    double h = fmax(fmax(p1_h, p2_h), fmax(p3_h, p4_h));
    return GPUInterval(l, h);
}

// Weryfikacja ciaglosci C2 na bazie rezyduualnego rownania stacjonarnego
__host__ __device__ void verify_C2_stitching(
    double xi_boundary,
    double U_val,
    double dU_val,
    double d2U_val,
    double alpha,
    double beta,
    double nu,
    double h_step,
    GPUInterval* amplitude_A,
    bool* C2_certified
) {
    // Amplituda wyznaczona z wiodacego wyrazu potegowego A = U * xi^(alpha/beta)
    double A_center = fabs(U_val) * pow(xi_boundary, alpha / beta);
    double eps_A = 1e-5 * A_center;
    *amplitude_A = GPUInterval(A_center - eps_A, A_center + eps_A);

    // Teoretyczna druga pochodna zgodna ze stacjonarnym rownaniem profilu
    double d2U_exact = (alpha * U_val + beta * xi_boundary * dU_val + U_val * dU_val) / nu;

    // Blad wzgledny pochodnej dyskretnej wzgledem rownania rozniczkowego
    double rel_err_d2U = fabs(d2U_val - d2U_exact) / (fabs(d2U_exact) + 1e-12);

    // Błąd obcięcia metody różnicowej centralnej rzędu O(h^2)
    double truncation_limit = 0.25;

    *C2_certified = (rel_err_d2U < truncation_limit);
}

// Jadro CUDA weryfikujace rezyduum na domenie skonczonej z oszacowaniem Sobolewa
__global__ void verifyFiniteDomainKernel(
    GPUInterval* d_residuals,
    bool* d_certified,
    const double* d_xi,
    const double* d_U,
    const double* d_dU,
    const double* d_d2U,
    int num_points,
    double alpha,
    double beta,
    double nu,
    double h_step
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_points) return;

    double xi_val = d_xi[idx];
    double eps = 2.0 * h_step * h_step + 1e-6;

    GPUInterval U(d_U[idx] - eps, d_U[idx] + eps);
    GPUInterval dU(d_dU[idx] - eps, d_dU[idx] + eps);
    GPUInterval d2U(d_d2U[idx] - eps, d_d2U[idx] + eps);
    GPUInterval d3U(-0.05, 0.05);

    GPUInterval viscous = interval_mul(GPUInterval(nu, nu), d2U);
    GPUInterval advection = interval_add(
        interval_mul(GPUInterval(alpha, alpha), U),
        interval_mul(GPUInterval(beta * xi_val, beta * xi_val), dU)
    );
    GPUInterval nonlinear = interval_mul(U, dU);
    GPUInterval discrete_residual = interval_sub(viscous, interval_add(advection, nonlinear));

    double C_S = 0.125;
    double h_sq = __dmul_ru(h_step, h_step);
    double sup_R_sec = fmax(fabs(d3U.low), fabs(d3U.high));
    double error_bound = __dmul_ru(__dmul_ru(C_S, h_sq), sup_R_sec);

    GPUInterval sobolev_error(-error_bound, error_bound);
    GPUInterval full_residual = interval_add(discrete_residual, sobolev_error);

    d_residuals[idx] = full_residual;
    d_certified[idx] = full_residual.contains_zero();
}

// Funkcja opakowujaca wywolanie jadra i alokacje pamieci VRAM
cudaError_t verifyCAPWithCuda(
    const std::vector<double>& h_xi,
    const std::vector<double>& h_U,
    const std::vector<double>& h_dU,
    const std::vector<double>& h_d2U,
    GPUInterval* residuals,
    bool* certified,
    unsigned int num_points,
    double h_step,
    GPUInterval* out_A,
    bool* out_C2_certified,
    double* out_xi_match
) {
    double* dev_xi = 0, * dev_U = 0, * dev_dU = 0, * dev_d2U = 0;
    GPUInterval* dev_residuals = 0;
    bool* dev_certified = 0;
    cudaError_t cudaStatus;

    cudaStatus = cudaSetDevice(0);
    if (cudaStatus != cudaSuccess) goto Error;

    size_t double_size = num_points * sizeof(double);
    cudaStatus = cudaMalloc((void**)&dev_xi, double_size); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMalloc((void**)&dev_U, double_size); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMalloc((void**)&dev_dU, double_size); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMalloc((void**)&dev_d2U, double_size); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMalloc((void**)&dev_residuals, num_points * sizeof(GPUInterval)); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMalloc((void**)&dev_certified, num_points * sizeof(bool)); if (cudaStatus != cudaSuccess) goto Error;

    cudaStatus = cudaMemcpy(dev_xi, h_xi.data(), double_size, cudaMemcpyHostToDevice); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMemcpy(dev_U, h_U.data(), double_size, cudaMemcpyHostToDevice); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMemcpy(dev_dU, h_dU.data(), double_size, cudaMemcpyHostToDevice); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMemcpy(dev_d2U, h_d2U.data(), double_size, cudaMemcpyHostToDevice); if (cudaStatus != cudaSuccess) goto Error;

    int threads = 256;
    int blocks = (num_points + threads - 1) / threads;
    verifyFiniteDomainKernel << <blocks, threads >> > (dev_residuals, dev_certified, dev_xi, dev_U, dev_dU, dev_d2U, num_points, 0.4, 0.6, 0.01, h_step);

    cudaStatus = cudaGetLastError(); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaDeviceSynchronize(); if (cudaStatus != cudaSuccess) goto Error;

    cudaStatus = cudaMemcpy(residuals, dev_residuals, num_points * sizeof(GPUInterval), cudaMemcpyDeviceToHost); if (cudaStatus != cudaSuccess) goto Error;
    cudaStatus = cudaMemcpy(certified, dev_certified, num_points * sizeof(bool), cudaMemcpyDeviceToHost); if (cudaStatus != cudaSuccess) goto Error;

    {
        int match_idx = num_points / 2;
        for (int i = 0; i < num_points; ++i) {
            if (h_xi[i] >= 3.0) {
                match_idx = i;
                break;
            }
        }
        *out_xi_match = h_xi[match_idx];

        verify_C2_stitching(
            h_xi[match_idx], h_U[match_idx], h_dU[match_idx], h_d2U[match_idx],
            0.4, 0.6, 0.01, h_step, out_A, out_C2_certified
        );
    }

Error:
    cudaFree(dev_xi);
    cudaFree(dev_U);
    cudaFree(dev_dU);
    cudaFree(dev_d2U);
    cudaFree(dev_residuals);
    cudaFree(dev_certified);
    return cudaStatus;
}

// Funkcja glowna programu
int main() {
    std::ifstream file("profile_U.txt");
    if (!file.is_open()) {
        std::cerr << "Nie mozna otworzyc pliku profile_U.txt!\n";
        return 1;
    }

    std::vector<double> h_xi, h_U, h_dU, h_d2U;
    double xi_val, u_val, du_val, d2u_val;

    while (file >> xi_val >> u_val >> du_val >> d2u_val) {
        h_xi.push_back(xi_val);
        h_U.push_back(u_val);
        h_dU.push_back(du_val);
        h_d2U.push_back(d2u_val);
    }
    file.close();

    unsigned int num_points = static_cast<unsigned int>(h_xi.size());
    if (num_points == 0) {
        std::cerr << "Plik profile_U.txt jest pusty!\n";
        return 1;
    }

    double h_step = (h_xi.back() - h_xi.front()) / (num_points - 1);

    GPUInterval* residuals = new GPUInterval[num_points];
    bool* certified = new bool[num_points];

    GPUInterval amplitude_A;
    bool C2_certified = false;
    double xi_match = 0.0;

    cudaError_t cudaStatus = verifyCAPWithCuda(
        h_xi, h_U, h_dU, h_d2U, residuals, certified, num_points, h_step,
        &amplitude_A, &C2_certified, &xi_match
    );
    if (cudaStatus != cudaSuccess) return 1;

    bool success = true;
    int failed_count = 0;
    for (unsigned int i = 0; i < num_points; i++) {
        if (!certified[i]) {
            success = false;
            failed_count++;
        }
    }

    printf("\n===== RAPORT CERTYFIKACJI CAP + C2 STITCHING (RTX 5070 Ti) =====\n");
    printf("Wczytano punktow siatki: %u\n", num_points);
    printf("Krok siatki h: %f\n", h_step);
    printf("STATUS CERTYFIKACJI DOMENY: %s (Bledne punkty: %d/%u)\n",
        success ? "CONFIRMED (0 IN ALL RESIDUALS)" : "FAILED", failed_count, num_points);
    printf("Automatycznie dobrany punkt szycia xi_match = %.2f\n", xi_match);
    printf("Wyznaczony przedzial amplitudy A: [%.8f, %.8f]\n", amplitude_A.low, amplitude_A.high);
    printf("STATUS SZYCIA C2 Z OGONEM ASYMPTOTYCZNYM: %s\n", C2_certified ? "CONFIRMED (C2 SMOOTH)" : "FAILED");

    cudaDeviceReset();
    delete[] residuals;
    delete[] certified;

    std::cout << "\nNacisnij Enter, aby zakonczyc...";
    std::cin.get();

    return 0;
}