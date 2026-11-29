#include "app/EngineWrapper.hpp"
#include "app/PICApp.hpp"
#include "app/VerificationReport.hpp"
#include "data/grid/include/grid.hpp"
#include "engine/PICEngine.hpp"
#include "engine/modules/boundary/PeriodicFieldBoundary.hpp"
#include "engine/modules/boundary/PeriodicParticleBoundary.hpp"
#include "engine/modules/deposit/Deposit.hpp"
#include "engine/modules/diagnostics/EnergyDiagnostic.hpp"
#include "engine/modules/diagnostics/LandauVerifier.hpp"
#include "engine/modules/field/YeeMaxwell.hpp"
#include "engine/modules/gather/Gather.hpp"
#include "engine/modules/injector/Injectors.hpp"
#include "engine/modules/pusher/BorisPusher.hpp"
#include "kernels/shapes/shape.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <numbers>
#include <sstream>
#include <tuple>
#include <vector>

int main()
{
    // 1. Simulation & Plasma Parameters (L = 25.6, k * lambda_D ~ 0.396, linear regime omega_B < gamma)
    constexpr std::size_t grid_cells = 128;
    constexpr double      dx         = 0.2;
    constexpr double      dt         = 0.005;
    constexpr std::size_t ppc        = 3000;
    constexpr std::size_t nsteps     = 1200;
    constexpr std::size_t BS         = 256;
    constexpr float       target_n0  = 0.5f;

    constexpr float  v1   = 0.03f; // Linear perturbation (omega_B < gamma) avoiding particle trapping
    constexpr double v_th = 2.55;  // Electron thermal velocity (lambda_D / dx ~ 8.06)

    constexpr double energy_drift_tol_pct = 2.0;
    constexpr double freq_tol_pct         = 5.0;
    constexpr double gamma_tol_pct        = 15.0;

    assert(dt <= 0.95 * dx && "CFL condition violated.");

    Grid grid(grid_cells, dx, /*guards=*/4);

    using Shape     = kernels::shapes::SplineShape<3>;
    using Field     = pico::modules::field::YeeMaxwell<BS>;
    using Push      = pico::modules::pusher::BorisPusher<BS>;
    using Gather    = pico::modules::gather::Gather<Shape, BS>;
    using Dep       = pico::modules::deposit::EsirkepovDeposit<Shape, BS>;
    using BoundaryF = pico::modules::boundary::PeriodicBoundaryFieldHandler<BS>;
    using BoundaryP = pico::modules::boundary::PeriodicBoundaryParticleHandler<BS>;
    using Injector  = pico::modules::injector::NoInjector<BS>;

    using EngineT = PICEngine<Field, Gather, Push, Dep, BoundaryF, BoundaryP, Injector, BS>;

    // 2. Initialize Engine & Thermal Maxwellian Species with Sinusoidal Velocity Perturbation
    EngineT engine_instance{grid};

    const double L = static_cast<double>(grid_cells) * dx;
    const double k = 2.0 * std::numbers::pi / L;

    engine_instance.add_species_thermal_profile(
            ppc, [](double) { return target_n0; }, static_cast<float>(v_th),
            [v1, k](double x)
            {
                const float vx_wave = static_cast<float>(static_cast<double>(v1) * std::sin(k * x));
                return std::tuple{vx_wave, 0.0f, 0.0f};
            },
            /*base_charge=*/-1.0f,
            /*base_mass=*/1.0f,
            /*seed=*/42u);

    auto  wrapper          = std::make_unique<EngineWrapper<EngineT>>(std::move(engine_instance));
    auto* concrete_wrapper = wrapper.get();

    // Precompute fundamental mode (m = 1) Fourier basis at Yee half-cell centers x_{i+1/2}
    std::vector<double> cos_kx(grid_cells);
    std::vector<double> sin_kx(grid_cells);
    for (std::size_t i = 0; i < grid_cells; ++i)
    {
        const double x_half = (static_cast<double>(i) + 0.5) * dx;
        cos_kx[i]           = std::cos(k * x_half);
        sin_kx[i]           = std::sin(k * x_half);
    }
    const double fourier_norm = 2.0 / static_cast<double>(grid_cells);

    pico::diagnostics::LandauDampingVerifier verifier(dt, dx, k, v_th, target_n0);
    using EnergyDiag = pico::diagnostics::EnergyDiagnostic<EngineT>;

    PICApp app(std::move(wrapper), dt);

    // 3. Execution & Wall-Clock Benchmark Loop
    double     cached_total_energy = 0.0;
    const auto start_wall_time     = std::chrono::high_resolution_clock::now();

    app.run(nsteps,
            [&](int step)
            {
                const auto& eng    = concrete_wrapper->engine();
                const auto& ex_fld = eng.fields().E;

                // Project E_x onto k = 2*pi / L to isolate the coherent mode from multi-mode shot noise
                double cos_sum = 0.0;
                double sin_sum = 0.0;
                for (std::size_t i = 0; i < grid_cells; ++i)
                {
                    const double ex = static_cast<double>(ex_fld.field_x(grid.physical_to_buffer(i)));
                    cos_sum += ex * cos_kx[i];
                    sin_sum += ex * sin_kx[i];
                }

                const double a1         = fourier_norm * cos_sum;
                const double b1         = fourier_norm * sin_sum;
                const double e_ex_mode1 = 0.25 * L * (a1 * a1 + b1 * b1);

                if (step % 10 == 0)
                {
                    cached_total_energy = EnergyDiag::evaluate(eng).e_total();
                }

                verifier.record_step(e_ex_mode1, cached_total_energy);
            });

    const auto   end_wall_time = std::chrono::high_resolution_clock::now();
    const double total_sec     = std::chrono::duration<double>(end_wall_time - start_wall_time).count();

    // 4. Physical Verification & Performance Metrics
    const auto res = verifier.verify(energy_drift_tol_pct, freq_tol_pct, gamma_tol_pct);

    const std::size_t total_particles = concrete_wrapper->engine().total_particles();
    const double      mup_s           = ((static_cast<double>(total_particles) * nsteps) / total_sec) / 1e6;

    // 5. Output Summary Report
    std::ostringstream title_ss;
    title_ss << "Landau Damping Verification (k = " << std::fixed << std::setprecision(3) << k << ")";

    pico::ui::VerificationReport report("Landau Damping Benchmark", res.passed, title_ss.str());

    report.add_row("Total Active Particles", std::to_string(total_particles));
    report.add_fixed_row("Execution Time", total_sec, 3, "s");
    report.add_fixed_row("Throughput", mup_s, 2, "MUP/s");

    report.add_pct_row("Max Energy Drift", res.max_energy_drift_pct, res.max_energy_drift_pct <= energy_drift_tol_pct);
    report.add_fixed_row("Measured Frequency (wr)", res.measured_freq, 4, "omega0^-1");
    report.add_fixed_row("Expected Frequency (wr)", res.expected_freq, 4, "omega0^-1");
    report.add_pct_row("Frequency Error", res.freq_error_pct, res.freq_error_pct <= freq_tol_pct);

    report.add_fixed_row("Measured Damping Rate (gamma)", res.measured_gamma, 5, "omega0^-1");
    report.add_fixed_row("Expected Damping Rate (gamma)", res.expected_gamma, 5, "omega0^-1");
    report.add_pct_row("Damping Rate Error", res.gamma_error_pct, res.gamma_error_pct <= gamma_tol_pct);

    report.print();
    return report.passed() ? 0 : 1;
}
