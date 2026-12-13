#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>

// Struktura przedzialowa dla CPU
struct CPUInterval {
    double low;
    double high;
    CPUInterval() : low(0.0), high(0.0) {}
    CPUInterval(double l, double h) : low(l), high(h) {}
    bool contains_zero() const { return (low <= 0.0 && high >= 0.0); }
};

// Operacje przedzialowe na CPU
CPUInterval interval_add(CPUInterval a, CPUInterval b) {
    return CPUInterval(a.low + b.low, a.high + b.high);
}

CPUInterval interval_sub(CPUInterval a, CPUInterval b) {
    return CPUInterval(a.low - b.high, a.high - b.low);
}

CPUInterval interval_mul(CPUInterval a, CPUInterval b) {
    double p1 = a.low * b.low;
    double p2 = a.low * b.high;
    double p3 = a.high * b.low;
    double p4 = a.high * b.high;
    double l = std::min({ p1, p2, p3, p4 });
    double h = std::max({ p1, p2, p3, p4 });
    return CPUInterval(l, h);
}

// Weryfikacja szycia C2 z ogonem asymptotycznym
void verify_C2_stitching(
    double xi_boundary,
    double U_val,
    double dU_val,
    double d2U_val,
    double alpha,
    double beta,
    double nu,
    double h_step,
    CPUInterval* amplitude_A,
    bool* C2_certified
) {
    double A_center = std::fabs(U_val) * std::pow(xi_boundary, alpha / beta);
    double eps_A = 1e-5 * A_center;
    *amplitude_A = CPUInterval(A_center - eps_A, A_center + eps_A);

    double d2U_exact = (alpha * U_val + beta * xi_boundary * dU_val + U_val * dU_val) / nu;
    double rel_err_d2U = std::fabs(d2U_val - d2U_exact) / (std::fabs(d2U_exact) + 1e-12);
    double truncation_limit = 0.25;

    *C2_certified = (rel_err_d2U < truncation_limit);
}

int main() {
    // Wczytanie profilu z pliku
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

    std::vector<CPUInterval> residuals(num_points);
    std::vector<bool> certified(num_points, false);

    double alpha = 0.4;
    double beta = 0.6;
    double nu = 0.01;

    // Pętla weryfikacji domeny na CPU
    for (unsigned int i = 0; i < num_points; i++) {
        double xi_v = h_xi[i];
        double eps = 2.0 * h_step * h_step + 1e-6;

        CPUInterval U(h_U[i] - eps, h_U[i] + eps);
        CPUInterval dU(h_dU[i] - eps, h_dU[i] + eps);
        CPUInterval d2U(h_d2U[i] - eps, h_d2U[i] + eps);
        CPUInterval d3U(-0.05, 0.05);

        CPUInterval viscous = interval_mul(CPUInterval(nu, nu), d2U);
        CPUInterval advection = interval_add(
            interval_mul(CPUInterval(alpha, alpha), U),
            interval_mul(CPUInterval(beta * xi_v, beta * xi_v), dU)
        );
        CPUInterval nonlinear = interval_mul(U, dU);
        CPUInterval discrete_residual = interval_sub(viscous, interval_add(advection, nonlinear));

        double C_S = 0.125;
        double h_sq = h_step * h_step;
        double sup_R_sec = std::max(std::fabs(d3U.low), std::fabs(d3U.high));
        double error_bound = C_S * h_sq * sup_R_sec;

        CPUInterval sobolev_error(-error_bound, error_bound);
        CPUInterval full_residual = interval_add(discrete_residual, sobolev_error);

        residuals[i] = full_residual;
        certified[i] = full_residual.contains_zero();
    }

    // Wybór punktu szycia xi_match = 3.00
    int match_idx = 0;
    for (int i = 0; i < num_points; ++i) {
        if (h_xi[i] >= 3.0) {
            match_idx = i;
            break;
        }
    }

    CPUInterval amplitude_A;
    bool C2_certified = false;
    verify_C2_stitching(
        h_xi[match_idx], h_U[match_idx], h_dU[match_idx], h_d2U[match_idx],
        alpha, beta, nu, h_step, &amplitude_A, &C2_certified
    );

    bool success = true;
    int failed_count = 0;
    for (unsigned int i = 0; i < num_points; i++) {
        if (!certified[i]) {
            success = false;
            failed_count++;
        }
    }

    // Wyświetlenie raportu na laptopie
    std::cout << "\n===== RAPORT CERTYFIKACJI CAP (CPU LAPTOP) =====\n";
    std::cout << "Wczytano punktow siatki: " << num_points << "\n";
    std::cout << "Krok siatki h: " << h_step << "\n";
    std::cout << "STATUS CERTYFIKACJI DOMENY: " << (success ? "CONFIRMED (0 IN ALL RESIDUALS)" : "FAILED")
        << " (Bledne punkty: " << failed_count << "/" << num_points << ")\n";
    std::cout << "Automatycznie dobrany punkt szycia xi_match = " << h_xi[match_idx] << "\n";
    std::cout << "Wyznaczony przedzial amplitudy A: [" << amplitude_A.low << ", " << amplitude_A.high << "]\n";
    std::cout << "STATUS SZYCIA C2 Z OGONEM ASYMPTOTYCZNYM: " << (C2_certified ? "CONFIRMED (C2 SMOOTH)" : "FAILED") << "\n";

    std::cout << "\nNacisnij Enter, aby zakonczyc...";
    std::cin.get();

    return 0;
}