#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>

// Function solving tridiagonal matrix system using Thomas algorithm
void solve_tridiagonal(int n, const std::vector<double>& a, const std::vector<double>& b, const std::vector<double>& c, const std::vector<double>& d, std::vector<double>& x) {
    std::vector<double> c_prime(n, 0.0);
    std::vector<double> d_prime(n, 0.0);

    c_prime[0] = c[0] / b[0];
    d_prime[0] = d[0] / b[0];

    for (int i = 1; i < n; i++) {
        double m = 1.0 / (b[i] - a[i] * c_prime[i - 1]);
        c_prime[i] = c[i] * m;
        d_prime[i] = (d[i] - a[i] * d_prime[i - 1]) * m;
    }

    x[n - 1] = d_prime[n - 1];
    for (int i = n - 2; i >= 0; i--) {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
}

// Main function for Newton method profile generation
int main() {
    int n = 2048;
    double xi_min = 0.1, xi_max = 5.0;
    double h = (xi_max - xi_min) / (n - 1);
    double alpha = 0.4, beta = 0.6, nu = 0.01;

    std::vector<double> U(n, 0.0);
    std::vector<double> xi(n, 0.0);

    // Initial guess formulation
    for (int i = 0; i < n; i++) {
        xi[i] = xi_min + i * h;
        U[i] = 1.0 / (xi[i] * xi[i] + 1.0);
    }

    std::vector<double> a(n, 0.0), b(n, 0.0), c(n, 0.0), d(n, 0.0), delta_U(n, 0.0);

    // Newton method loop
    for (int iter = 0; iter < 10; iter++) {
        for (int i = 1; i < n - 1; i++) {
            double dU_val = (U[i + 1] - U[i - 1]) / (2.0 * h);
            double d2U_val = (U[i + 1] - 2.0 * U[i] + U[i - 1]) / (h * h);

            double F = nu * d2U_val - alpha * U[i] - beta * xi[i] * dU_val - U[i] * dU_val;

            a[i] = nu / (h * h) + beta * xi[i] / (2.0 * h) + U[i] / (2.0 * h);
            b[i] = -2.0 * nu / (h * h) - alpha - dU_val;
            c[i] = nu / (h * h) - beta * xi[i] / (2.0 * h) - U[i] / (2.0 * h);
            d[i] = -F;
        }

        // Boundary conditions enforcement
        b[0] = 1.0; c[0] = 0.0; d[0] = 0.0;
        a[n - 1] = 0.0; b[n - 1] = 1.0; d[n - 1] = 0.0;

        solve_tridiagonal(n, a, b, c, d, delta_U);

        for (int i = 0; i < n; i++) {
            U[i] += delta_U[i];
        }
    }

    // Export output to file
    std::ofstream file("profile_U.txt");
    for (int i = 1; i < n - 1; i++) {
        double dU_val = (U[i + 1] - U[i - 1]) / (2.0 * h);
        double d2U_val = (U[i + 1] - 2.0 * U[i] + U[i - 1]) / (h * h);
        file << xi[i] << " " << U[i] << " " << dU_val << " " << d2U_val << "\n";
    }
    file.close();

    std::cout << "Profil zostal wygenerowany i zapisany do pliku profile_U.txt\n";
    return 0;
}