#include <gtest/gtest.h>
#include "inv/inv.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

TEST(Point3DTest, BasicVectorOperations) {
    inv::Point3D<double> p1(1.0, 2.0, 3.0);
    inv::Point3D<double> p2(4.0, 5.0, 6.0);

    auto sum = p1 + p2;
    EXPECT_DOUBLE_EQ(sum.x, 5.0);
    EXPECT_DOUBLE_EQ(sum.y, 7.0);
    EXPECT_DOUBLE_EQ(sum.z, 9.0);

    auto diff = p2 - p1;
    EXPECT_DOUBLE_EQ(diff.x, 3.0);
    EXPECT_DOUBLE_EQ(diff.y, 3.0);
    EXPECT_DOUBLE_EQ(diff.z, 3.0);

    EXPECT_DOUBLE_EQ(p1.dot(p2), 1.0 * 4.0 + 2.0 * 5.0 + 3.0 * 6.0);
    EXPECT_DOUBLE_EQ(p1.norm_squared(), 1.0 + 4.0 + 9.0);
    EXPECT_DOUBLE_EQ(p1.norm(), std::sqrt(14.0));

    auto cross = p1.cross(p2);
    // (2*6 - 3*5, 3*4 - 1*6, 1*5 - 2*4) = (-3, 6, -3)
    EXPECT_DOUBLE_EQ(cross.x, -3.0);
    EXPECT_DOUBLE_EQ(cross.y, 6.0);
    EXPECT_DOUBLE_EQ(cross.z, -3.0);
}

TEST(VoxelGridTest, IndexingAndCoordinates) {
    const std::size_t nx = 10, ny = 8, nz = 5;
    const double dx = 20.0, dy = 25.0, dz = 10.0;
    const double x0 = 100.0, y0 = 200.0, z0 = 50.0;

    inv::VoxelGrid<double> grid(nx, ny, nz, x0, y0, z0, dx, dy, dz);

    EXPECT_EQ(grid.nx(), nx);
    EXPECT_EQ(grid.ny(), ny);
    EXPECT_EQ(grid.nz(), nz);
    EXPECT_EQ(grid.total_cells(), nx * ny * nz);

    EXPECT_DOUBLE_EQ(grid.x_max(), x0 + nx * dx);
    EXPECT_DOUBLE_EQ(grid.y_max(), y0 + ny * dy);
    EXPECT_DOUBLE_EQ(grid.z_max(), z0 + nz * dz);
    EXPECT_DOUBLE_EQ(grid.cell_volume(), dx * dy * dz);

    // Test coordinate encoding & decoding
    for (std::size_t ix = 0; ix < nx; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t iz = 0; iz < nz; ++iz) {
                std::size_t idx = grid.index(ix, iy, iz);
                std::size_t dec_ix, dec_iy, dec_iz;
                grid.decode_index(idx, dec_ix, dec_iy, dec_iz);
                EXPECT_EQ(dec_ix, ix);
                EXPECT_EQ(dec_iy, iy);
                EXPECT_EQ(dec_iz, iz);
            }
        }
    }

    // Cell center check
    auto center000 = grid.cell_center(0, 0, 0);
    EXPECT_DOUBLE_EQ(center000.x, x0 + 0.5 * dx);
    EXPECT_DOUBLE_EQ(center000.y, y0 + 0.5 * dy);
    EXPECT_DOUBLE_EQ(center000.z, z0 + 0.5 * dz);
}

TEST(VoxelGridTest, ValueAccessAndStatistics) {
    inv::VoxelGrid<double> grid(4, 4, 4, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 0.0);
    EXPECT_DOUBLE_EQ(grid.min_value(), 0.0);
    EXPECT_DOUBLE_EQ(grid.max_value(), 0.0);
    EXPECT_DOUBLE_EQ(grid.l2_norm(), 0.0);

    grid(1, 2, 3) = 2.5;
    grid(3, 1, 0) = -1.5;

    EXPECT_DOUBLE_EQ(grid(1, 2, 3), 2.5);
    EXPECT_DOUBLE_EQ(grid(3, 1, 0), -1.5);
    EXPECT_DOUBLE_EQ(grid.max_value(), 2.5);
    EXPECT_DOUBLE_EQ(grid.min_value(), -1.5);
    EXPECT_DOUBLE_EQ(grid.l2_norm(), std::sqrt(2.5 * 2.5 + 1.5 * 1.5));
}

TEST(ForwardKernelTest, AnalyticalPrismGravityProperties) {
    inv::Point3D<double> p_min(0.0, 0.0, 100.0);
    inv::Point3D<double> p_max(100.0, 100.0, 200.0);

    // Observation at surface directly above center
    inv::Point3D<double> obs_center(50.0, 50.0, 0.0);

    // Zero density contrast gives zero gravity
    double gz_zero = inv::ForwardKernel<double>::prism_gravity_gz(obs_center, p_min, p_max, 0.0);
    EXPECT_DOUBLE_EQ(gz_zero, 0.0);

    // Positive density contrast produces downward (positive gz) gravity anomaly
    double gz_1 = inv::ForwardKernel<double>::prism_gravity_gz(obs_center, p_min, p_max, 0.5);
    EXPECT_GT(gz_1, 0.0);

    // Linearity: doubling density contrast exactly doubles gz
    double gz_2 = inv::ForwardKernel<double>::prism_gravity_gz(obs_center, p_min, p_max, 1.0);
    EXPECT_NEAR(gz_2, 2.0 * gz_1, 1e-12);

    // Spatial symmetry: points placed symmetrically around the center have identical response
    inv::Point3D<double> obs_east(150.0, 50.0, 0.0);
    inv::Point3D<double> obs_west(-50.0, 50.0, 0.0);
    double gz_east = inv::ForwardKernel<double>::prism_gravity_gz(obs_east, p_min, p_max, 0.5);
    double gz_west = inv::ForwardKernel<double>::prism_gravity_gz(obs_west, p_min, p_max, 0.5);
    EXPECT_NEAR(gz_east, gz_west, 1e-12);

    // Distance attenuation: an observation point farther away has smaller gz
    inv::Point3D<double> obs_far(500.0, 50.0, 0.0);
    double gz_far = inv::ForwardKernel<double>::prism_gravity_gz(obs_far, p_min, p_max, 0.5);
    EXPECT_LT(gz_far, gz_1);
}

TEST(FocusingMetricsTest, MinimumSupportAndGradientSupport) {
    inv::VoxelGrid<double> grid(10, 10, 10, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 0.0);

    // Zero grid has S_MS = 0 and S_MGS = 0
    double ms_zero = inv::FocusingEvaluator<double>::compute_minimum_support(grid, 1e-3);
    double mgs_zero = inv::FocusingEvaluator<double>::compute_minimum_gradient_support(grid, 1e-3);
    EXPECT_DOUBLE_EQ(ms_zero, 0.0);
    EXPECT_DOUBLE_EQ(mgs_zero, 0.0);

    // A single cell with high value (m >> e) should contribute approx 1.0 to S_MS
    grid(5, 5, 5) = 1.0;
    double ms_one = inv::FocusingEvaluator<double>::compute_minimum_support(grid, 1e-3);
    // (1.0)^2 / (1.0^2 + 1e-6) ~= 1.0 - 1e-6
    EXPECT_NEAR(ms_one, 1.0, 1e-4);

    // Gradient support should be non-zero because of the sharp step around cell (5,5,5)
    double mgs_one = inv::FocusingEvaluator<double>::compute_minimum_gradient_support(grid, 1e-3);
    EXPECT_GT(mgs_one, 0.0);

    // IRLS weights
    std::vector<double> weights;
    inv::FocusingEvaluator<double>::compute_irls_weights(grid, weights, 1e-3);
    EXPECT_EQ(weights.size(), grid.total_cells());

    // In background cells (value 0), weight = 1/e = 1000
    std::size_t idx_bg = grid.index(0, 0, 0);
    EXPECT_NEAR(weights[idx_bg], 1000.0, 1e-5);

    // In anomalous cell (value 1.0), weight = 1 / sqrt(1^2 + e^2) ~= 1.0
    std::size_t idx_anom = grid.index(5, 5, 5);
    EXPECT_NEAR(weights[idx_anom], 1.0, 1e-3);
}

TEST(InversionEngineTest, RunInversionExecution) {
    inv::InversionConfig cfg;
    cfg.nx = 8;
    cfg.ny = 8;
    cfg.nz = 4;
    cfg.dx = 50.0;
    cfg.dy = 50.0;
    cfg.dz = 50.0;
    cfg.coarse_to_fine_levels = 3;

    inv::InversionEngine engine(cfg);
    std::vector<double> obs(8 * 8, 1.5); // uniform 1.5 mGal field

    inv::VoxelGrid<double> out_model;
    inv::InversionStats stats;

    bool ok = engine.invert_gravity_field(obs, 8, 8, out_model, stats);
    EXPECT_TRUE(ok);
    EXPECT_EQ(out_model.nx(), 8);
    EXPECT_EQ(out_model.ny(), 8);
    EXPECT_EQ(out_model.nz(), 4);
    EXPECT_EQ(stats.levels_completed, 3);
    EXPECT_GT(stats.elapsed_time_ms, 0.0);
    EXPECT_GE(out_model.max_value(), cfg.min_density);
    EXPECT_LE(out_model.max_value(), cfg.max_density);
}

TEST(InversionEngineTest, JsonExchangeSerialization) {
    inv::InversionSetup setup;
    setup.mode = "planar";
    setup.config.nx = 16;
    setup.config.ny = 16;
    setup.config.nz = 8;
    setup.config.coarse_to_fine_levels = 3;
    setup.obs_x = {0.0, 100.0, 200.0};
    setup.obs_y = {0.0, 100.0, 200.0};
    setup.obs_z = {0.0, 0.0, 0.0};
    setup.obs_gz = {1.2, 2.4, 0.8};

    // Serialize to JSON and parse back
    nlohmann::json j = setup.to_json();
    auto loaded = inv::InversionSetup::from_json(j);

    EXPECT_EQ(loaded.mode, "planar");
    EXPECT_EQ(loaded.config.nx, 16);
    EXPECT_EQ(loaded.config.coarse_to_fine_levels, 3);
    EXPECT_EQ(loaded.obs_gz.size(), 3);
    EXPECT_DOUBLE_EQ(loaded.obs_gz[1], 2.4);

    // Run setup through InversionEngine
    inv::InversionEngine engine;
    inv::InversionResult result;
    bool ok = engine.run_setup(loaded, result);
    EXPECT_TRUE(ok);
    EXPECT_EQ(result.density_grid.nx(), 16);
    EXPECT_EQ(result.stats.levels_completed, 3);

    // Result serialization round-trip
    nlohmann::json res_j = result.to_json();
    auto res_loaded = inv::InversionResult::from_json(res_j);
    EXPECT_EQ(res_loaded.density_grid.nx(), 16);
    EXPECT_EQ(res_loaded.stats.levels_completed, 3);
}

TEST(ForwardKernelTest, InterfaceMeshEvaluation) {
    inv::VoxelGrid<double> grid(4, 4, 4, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0, 0.0);
    grid(1, 1, 1) = 0.5; // g/cm^3 body

    std::vector<double> topo(5 * 5, 0.0); // flat 0m DEM
    std::vector<inv::Point3D<double>> obs = {
        {75.0, 75.0, -5.0}, // Directly above (1, 1, 1) center
        {300.0, 300.0, -5.0} // Far point
    };

    std::vector<double> gz;
    inv::ForwardKernel<double>::compute_gravity_field_interface_mesh(grid, topo, obs, gz);

    EXPECT_EQ(gz.size(), 2);
    EXPECT_GT(gz[0], 0.0); // Downward attraction is positive
    EXPECT_LT(gz[1], gz[0]); // Decays with distance
}

// ======================================================================================
// Focusing inversion: operators, functionals, recovery, coarse-to-fine, prior, topography
// ======================================================================================
#include <random>

namespace {
std::vector<double> random_vec(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd;
    std::vector<double> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
} // namespace

TEST(FftTest, RoundTripAndConvolutionTheorem) {
    inv::Fft2D fft(8, 4);
    auto re = random_vec(32, 3);
    std::vector<std::complex<double>> a(32);
    for (size_t i = 0; i < 32; ++i) a[i] = re[i];
    auto b = a;
    fft.forward(b);
    fft.inverse(b);
    for (size_t i = 0; i < 32; ++i) EXPECT_NEAR(std::abs(b[i] - a[i]), 0.0, 1e-12);
}

TEST(GravityOperatorTest, ToeplitzMatchesDenseAndDirectSummation) {
    inv::GridGeometry g{6, 5, 4, 0, 0, 0, 50, 40, 30};
    const double z_obs = -10.0;
    inv::ToeplitzGravityOperator T(g, z_obs);
    std::vector<inv::Point3D<double>> obs;
    for (size_t i = 0; i < g.nx; ++i)
        for (size_t j = 0; j < g.ny; ++j) obs.emplace_back(g.xc(i), g.yc(j), z_obs);
    inv::DenseGravityOperator D(g, obs);

    auto m = random_vec(g.cells(), 1);
    std::vector<double> dt, dd, dref;
    T.apply(m, dt);
    D.apply(m, dd);
    inv::VoxelGrid<double> vg(g.nx, g.ny, g.nz, 0, 0, 0, 50, 40, 30, 0.0);
    vg.data() = m;
    inv::ForwardKernel<double>::compute_gravity_field(vg, obs, dref);
    for (size_t i = 0; i < dt.size(); ++i) {
        EXPECT_NEAR(dt[i], dd[i], 1e-10);
        EXPECT_NEAR(dd[i], dref[i], 1e-10);
    }

    auto r = random_vec(g.columns(), 2);
    std::vector<double> gt, gd;
    T.apply_transpose(r, gt);
    D.apply_transpose(r, gd);
    for (size_t j = 0; j < gt.size(); ++j) EXPECT_NEAR(gt[j], gd[j], 1e-10);

    // adjointness <Gm, r> == <m, G^T r>
    double lhs = 0, rhs = 0;
    for (size_t i = 0; i < dt.size(); ++i) lhs += dt[i] * r[i];
    for (size_t j = 0; j < m.size(); ++j) rhs += m[j] * gt[j];
    EXPECT_NEAR(lhs, rhs, 1e-9);

    std::vector<double> c1, c2;
    T.column_norm_squared(c1);
    D.column_norm_squared(c2);
    for (size_t j = 0; j < c1.size(); ++j) EXPECT_NEAR(c1[j], c2[j], 1e-12);
}

TEST(GravityOperatorTest, PfldInterfaceMeshMatchesDirectInterfaceMeshEvaluation) {
    const inv::GridGeometry g{4, 4, 3, 0.0, 0.0, 10.0, 50.0, 40.0, 30.0};
    std::vector<inv::Point3D<double>> obs;
    for (std::size_t ix = 0; ix < g.nx; ++ix) {
        for (std::size_t iy = 0; iy < g.ny; ++iy) {
            obs.emplace_back(g.xc(ix), g.yc(iy), -10.0);
        }
    }

    std::vector<double> topo((g.nx + 1) * (g.ny + 1));
    for (std::size_t iy = 0; iy <= g.ny; ++iy) {
        for (std::size_t ix = 0; ix <= g.nx; ++ix) {
            topo[iy * (g.nx + 1) + ix] = g.z0 + 2.0 * static_cast<double>(ix) - 1.5 * static_cast<double>(iy);
        }
    }

    inv::PfldInterfaceMeshOperator op(g, obs, topo);
    EXPECT_TRUE(op.is_dense());

    auto m = random_vec(g.cells(), 42);
    std::vector<double> d_op;
    op.apply(m, d_op);

    // Direct evaluation via pfld::InterfaceMesh::build with densities
    pfld::InterfaceMesh<double> direct_mesh;
    direct_mesh.build(g.nx, g.ny, g.nz, g.x0, g.y0, g.dx, g.dy, g.dz, topo, m, g.z0, 0.0);
    std::vector<pfld::Point3Dd> pfld_obs;
    for (const auto& pt : obs) pfld_obs.emplace_back(pt.x, pt.y, pt.z);
    std::vector<double> d_direct;
    direct_mesh.compute_gravity_z(pfld_obs, d_direct);

    ASSERT_EQ(d_op.size(), d_direct.size());
    for (std::size_t i = 0; i < d_op.size(); ++i) {
        EXPECT_NEAR(d_op[i], d_direct[i], 1e-12);
    }

    // Adjointness test: <G m, r> == <m, G^T r>
    auto r = random_vec(g.columns(), 7);
    std::vector<double> g_adj;
    op.apply_transpose(r, g_adj);

    double lhs = 0.0, rhs = 0.0;
    for (std::size_t i = 0; i < d_op.size(); ++i) lhs += d_op[i] * r[i];
    for (std::size_t j = 0; j < m.size(); ++j) rhs += m[j] * g_adj[j];
    EXPECT_NEAR(lhs, rhs, 1e-10);
}

TEST(GravityOperatorTest, PfldInterfaceMeshMatchesNagyPrismAndToeplitzOnFlatPlane) {
    const inv::GridGeometry g{6, 5, 4, 0.0, 0.0, 10.0, 50.0, 40.0, 30.0};
    const double z_obs = -10.0;
    std::vector<inv::Point3D<double>> obs;
    for (std::size_t ix = 0; ix < g.nx; ++ix) {
        for (std::size_t iy = 0; iy < g.ny; ++iy) {
            obs.emplace_back(g.xc(ix), g.yc(iy), z_obs);
        }
    }

    inv::PfldInterfaceMeshOperator op_mesh(g, obs);
    inv::DenseGravityOperator op_dense(g, obs);
    inv::ToeplitzGravityOperator op_toep(g, z_obs);

    auto m = random_vec(g.cells(), 13);
    std::vector<double> d_mesh, d_dense, d_toep;
    op_mesh.apply(m, d_mesh);
    op_dense.apply(m, d_dense);
    op_toep.apply(m, d_toep);

    // Nagy prism and pfld InterfaceMesh evaluate the exact same Newton potential;
    // difference is only CODATA G precision (~6.7e-5 relative).
    for (std::size_t i = 0; i < d_mesh.size(); ++i) {
        EXPECT_NEAR(d_mesh[i], d_dense[i], 1e-3 * std::abs(d_dense[i]) + 1e-6);
        EXPECT_NEAR(d_dense[i], d_toep[i], 1e-10);
    }

    // Column norms match
    std::vector<double> s_mesh, s_dense;
    op_mesh.column_norm_squared(s_mesh);
    op_dense.column_norm_squared(s_dense);
    for (std::size_t j = 0; j < s_mesh.size(); ++j) {
        EXPECT_NEAR(s_mesh[j], s_dense[j], 1e-3 * s_dense[j] + 1e-8);
    }
}

TEST(FocusingMetricsTest, PhysicalFormsAreResolutionInvariant) {
    // Same physical block (100 m cube of 0.4 g/cm^3) on a 50 m lattice and on a 25 m lattice.
    inv::VoxelGrid<double> a(8, 8, 8, 0, 0, 0, 50, 50, 50, 0.0);
    inv::VoxelGrid<double> b(16, 16, 16, 0, 0, 0, 25, 25, 25, 0.0);
    for (size_t ix = 3; ix < 5; ++ix) for (size_t iy = 3; iy < 5; ++iy) for (size_t iz = 3; iz < 5; ++iz) a(ix, iy, iz) = 0.4;
    for (size_t ix = 6; ix < 10; ++ix) for (size_t iy = 6; iy < 10; ++iy) for (size_t iz = 6; iz < 10; ++iz) b(ix, iy, iz) = 0.4;
    using FE = inv::FocusingEvaluator<double>;
    const double va = FE::compute_minimum_support_volume(a, 1e-3);
    const double vb = FE::compute_minimum_support_volume(b, 1e-3);
    EXPECT_NEAR(va, 100.0 * 100.0 * 100.0, 1e-3 * 1e6);
    EXPECT_NEAR(va, vb, 1e-6 * va);
    // contact area of a 100 m cube = 6 * 100^2 (face based, jump form)
    EXPECT_NEAR(FE::compute_minimum_gradient_support_area(a, 1e-3), 6.0 * 100.0 * 100.0, 1.0);
    EXPECT_NEAR(FE::compute_minimum_gradient_support_area(b, 1e-3), 6.0 * 100.0 * 100.0, 1.0);
    // interior face count: 3 * n^2 * (n-1) faces
    EXPECT_NEAR(FE::interface_area(a), 3.0 * 8 * 8 * 7 * 2500.0, 1e-6);
}

namespace {
struct Prism {
    inv::InversionConfig cfg;
    inv::VoxelGrid<double> truth;
    std::vector<double> data;
    double sigma{0};
};

Prism make_prism(size_t n, size_t nz, double noise_frac, unsigned seed) {
    Prism p;
    p.cfg.nx = n; p.cfg.ny = n; p.cfg.nz = nz;
    p.cfg.dx = p.cfg.dy = p.cfg.dz = 50.0;
    p.truth = inv::VoxelGrid<double>(n, n, nz, 0, 0, 0, 50, 50, 50, 0.0);
    const size_t h = n / 10;
    for (size_t ix = n / 2 - h; ix < n / 2 + h; ++ix)
        for (size_t iy = n / 2 - h; iy < n / 2 + h; ++iy)
            for (size_t iz = nz / 5; iz < nz / 5 + nz / 4; ++iz) p.truth(ix, iy, iz) = 0.4;
    inv::GridGeometry g{n, n, nz, 0, 0, 0, 50, 50, 50};
    inv::ToeplitzGravityOperator T(g, -p.cfg.obs_height);
    T.apply(p.truth.data(), p.data);
    double mx = 0;
    for (double v : p.data) mx = std::max(mx, std::abs(v));
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, noise_frac * mx);
    for (auto& v : p.data) v += nd(rng);
    p.sigma = noise_frac * mx;
    p.cfg.noise_sigma = p.sigma;
    return p;
}

double positive_centroid_depth(const inv::VoxelGrid<double>& m) {
    double sw = 0, sz = 0;
    for (size_t ix = 0; ix < m.nx(); ++ix)
        for (size_t iy = 0; iy < m.ny(); ++iy)
            for (size_t iz = 0; iz < m.nz(); ++iz) {
                const double v = std::max(0.0, m(ix, iy, iz));
                sw += v;
                sz += v * (iz + 0.5) * m.dz();
            }
    return sw > 0 ? sz / sw : 0.0;
}

size_t support_cells(const inv::VoxelGrid<double>& m, double frac_of_max = 0.05) {
    const double thr = frac_of_max * std::max(m.max_value(), -m.min_value());
    size_t c = 0;
    for (size_t i = 0; i < m.total_cells(); ++i) c += (std::abs(m[i]) > thr);
    return c;
}
} // namespace

TEST(FocusingInversionTest, RecoversCompactPrismAndBeatsL2Baseline) {
    // 32 x 32 x 16 cells, truth = 0.4 g/cm^3 prism (6x6x4 cells) centred at z = 250 m, 2 % noise.
    Prism p = make_prism(32, 16, 0.02, 7);

    inv::InversionConfig fc = p.cfg;           // focused, 3 levels
    fc.irls_iterations = 6;
    fc.cg_max_iterations = 40;
    inv::VoxelGrid<double> focused;
    inv::InversionStats fs;
    ASSERT_TRUE(inv::InversionEngine(fc).invert_columns(p.data, focused, fs));

    inv::InversionConfig bc = p.cfg;           // Tikhonov L2 baseline, 1 level
    bc.focusing_enabled = false;
    bc.coarse_to_fine_levels = 1;
    bc.irls_iterations = 6;
    bc.cg_max_iterations = 40;
    inv::VoxelGrid<double> l2;
    inv::InversionStats bs;
    ASSERT_TRUE(inv::InversionEngine(bc).invert_columns(p.data, l2, bs));

    // Data are fitted near the noise level (discrepancy principle).
    EXPECT_LT(fs.final_chi_rms, 1.5);
    EXPECT_GT(fs.final_chi_rms, 0.5);
    EXPECT_EQ(fs.levels.size(), 3u);
    EXPECT_LT(fs.final_data_rms, fs.initial_data_rms);

    // Focusing recovers a compact body near the true depth; the L2 solution is smeared and too deep.
    const double zc_f = positive_centroid_depth(focused);
    const double zc_b = positive_centroid_depth(l2);
    EXPECT_NEAR(zc_f, 250.0, 100.0);
    EXPECT_LT(std::abs(zc_f - 250.0), std::abs(zc_b - 250.0));
    EXPECT_LT(support_cells(focused), support_cells(l2) / 4);
    EXPECT_LT(support_cells(focused), 600u);   // truth: 144 cells of 16384

    // Peak amplitude is recovered far better than with L2 (which underestimates it).
    EXPECT_GT(focused.max_value(), 1.5 * l2.max_value());
    EXPECT_LE(focused.max_value(), p.cfg.max_density + 1e-12);
}

TEST(FocusingInversionTest, CoarseToFineActuallyChangesAndRefinesTheSolution) {
    Prism p = make_prism(16, 8, 0.02, 11);
    inv::InversionConfig c1 = p.cfg;
    c1.coarse_to_fine_levels = 1;
    c1.irls_iterations = 4;
    c1.cg_max_iterations = 25;
    inv::InversionConfig c3 = p.cfg;
    c3.irls_iterations = 4;
    c3.cg_max_iterations = 25;
    inv::VoxelGrid<double> m1, m3;
    inv::InversionStats s1, s3;
    ASSERT_TRUE(inv::InversionEngine(c1).invert_columns(p.data, m1, s1));
    ASSERT_TRUE(inv::InversionEngine(c3).invert_columns(p.data, m3, s3));

    // Regression for the old engine, where every level overwrote the previous one (diff == 0).
    double diff = 0;
    for (size_t i = 0; i < m1.total_cells(); ++i) diff = std::max(diff, std::abs(m1[i] - m3[i]));
    EXPECT_GT(diff, 1e-3);

    // Levels have the expected sizes and the adaptive refinement shrinks the active set.
    ASSERT_EQ(s3.levels.size(), 3u);
    EXPECT_EQ(s3.levels[0].nx, 4u);
    EXPECT_EQ(s3.levels[1].nx, 8u);
    EXPECT_EQ(s3.levels[2].nx, 16u);
    EXPECT_LT(s3.levels[2].active_cells, 16u * 16u * 8u);
    EXPECT_LT(s3.levels[2].time_ms, 5.0 * s1.levels[0].time_ms + 1000.0);

    // No adaptivity -> all fine cells active.
    inv::InversionConfig cn = p.cfg;
    cn.adaptive_refinement = false;
    cn.irls_iterations = 4;
    cn.cg_max_iterations = 25;
    inv::VoxelGrid<double> mn;
    inv::InversionStats sn;
    ASSERT_TRUE(inv::InversionEngine(cn).invert_columns(p.data, mn, sn));
    EXPECT_EQ(sn.levels[2].active_cells, 16u * 16u * 8u);
}

TEST(FocusingInversionTest, PriorIsScaledAndImprovesStart) {
    Prism p = make_prism(32, 16, 0.02, 5);
    // A prior with the right shape but half the amplitude.
    std::vector<double> prior = p.truth.data();
    for (auto& v : prior) v *= 0.5;

    inv::InversionConfig c = p.cfg;
    inv::VoxelGrid<double> m;
    inv::InversionStats s;
    ASSERT_TRUE(inv::InversionEngine(c).invert_columns(p.data, m, s, {}, {}, &prior));
    EXPECT_TRUE(s.used_neural_transformer);
    EXPECT_LT(s.final_chi_rms, 1.5);
    EXPECT_NEAR(positive_centroid_depth(m), 250.0, 60.0);
    EXPECT_NEAR(m.max_value(), 0.4, 0.15);   // amplitude corrected by the data-driven rescale
}

TEST(FocusingInversionTest, TopographyMasksCellsAboveSurfaceAndUsesDensePath) {
    inv::InversionConfig c;
    c.nx = 8; c.ny = 8; c.nz = 4;
    c.dx = c.dy = c.dz = 50.0;
    c.z0 = 0.0;
    c.coarse_to_fine_levels = 2;
    // DEM sloping from z = 0 (west) to z = 100 m (east) -> terrain is LOWER to the east (z down).
    std::vector<double> topo(9 * 9);
    for (size_t iy = 0; iy < 9; ++iy)
        for (size_t ix = 0; ix < 9; ++ix) topo[iy * 9 + ix] = 12.5 * static_cast<double>(ix);
    std::vector<double> d(64);
    for (size_t ix = 0; ix < 8; ++ix)
        for (size_t iy = 0; iy < 8; ++iy) d[ix * 8 + iy] = std::exp(-0.5 * (std::pow(ix - 3.5, 2) + std::pow(iy - 3.5, 2)) / 2.0);
    inv::InversionEngine e(c);
    inv::VoxelGrid<double> m;
    inv::InversionStats s;
    ASSERT_TRUE(e.invert_columns(d, m, s, topo));
    size_t checked = 0;
    for (size_t ix = 0; ix < 8; ++ix)
        for (size_t iy = 0; iy < 8; ++iy)
            for (size_t iz = 0; iz < 4; ++iz) {
                const double zs = 12.5 * (ix + 0.5);          // mean of the 4 corner nodes
                if ((iz + 0.5) * 50.0 < zs) { EXPECT_EQ(m(ix, iy, iz), 0.0); ++checked; }
            }
    EXPECT_GT(checked, 0u);
    EXPECT_GT(s.levels.back().active_cells, 0u);
}

TEST(InversionEngineTest, RunSetupWithScatteredStationsAndPriorJson) {
    inv::InversionSetup setup;
    setup.config.nx = 16; setup.config.ny = 16; setup.config.nz = 8;
    setup.config.irls_iterations = 4;
    std::mt19937 rng(2);
    std::uniform_real_distribution<double> u(0.0, 800.0);
    for (int i = 0; i < 300; ++i) {
        const double x = u(rng), y = u(rng);
        setup.obs_x.push_back(x);
        setup.obs_y.push_back(y);
        setup.obs_z.push_back(-10.0);
        setup.obs_gz.push_back(0.5 * std::exp(-(std::pow(x - 400, 2) + std::pow(y - 400, 2)) / (2 * 120.0 * 120.0)));
    }
    setup.prior.assign(16 * 16 * 8, 0.0);
    nlohmann::json j = setup.to_json();
    auto loaded = inv::InversionSetup::from_json(j);
    EXPECT_EQ(loaded.prior.size(), 16u * 16u * 8u);
    EXPECT_EQ(loaded.config.irls_iterations, 4);

    inv::InversionEngine eng;
    inv::InversionResult r;
    ASSERT_TRUE(eng.run_setup(loaded, r));
    EXPECT_EQ(r.stats.levels.size(), 3u);
    EXPECT_GT(r.density_grid.max_value(), 0.0);

    auto rj = inv::InversionResult::from_json(r.to_json());
    EXPECT_EQ(rj.stats.levels.size(), 3u);
    EXPECT_NEAR(rj.stats.final_chi_rms, r.stats.final_chi_rms, 1e-12);

    inv::InversionSetup empty = loaded;
    empty.obs_x = {-1e6};
    empty.obs_y = {-1e6};
    empty.obs_gz = {1.0};
    empty.obs_z = {};
    EXPECT_FALSE(inv::InversionEngine().run_setup(empty, r));
}

TEST(InversionEngineTest, RefinePreviousRunsOnlyLastLevel) {
    inv::InversionSetup setup;
    setup.config.nx = 8; setup.config.ny = 8; setup.config.nz = 4;
    setup.config.coarse_to_fine_levels = 3;
    setup.config.refine_previous = true;
    setup.config.irls_iterations = 2;
    setup.config.cg_max_iterations = 20;

    for (std::size_t ix = 0; ix < 8; ++ix) {
        for (std::size_t iy = 0; iy < 8; ++iy) {
            setup.obs_x.push_back(ix * 50.0);
            setup.obs_y.push_back(iy * 50.0);
            setup.obs_z.push_back(-10.0);
            setup.obs_gz.push_back(2.0);
        }
    }
    setup.prior.assign(8 * 8 * 4, 0.2);

    inv::InversionEngine eng;
    inv::InversionResult r;
    ASSERT_TRUE(eng.run_setup(setup, r));
    // Must refine ONLY the last level (single level), bypassing coarse levels
    EXPECT_EQ(r.stats.levels_completed, 1);
    EXPECT_EQ(r.stats.levels.size(), 1u);
}

TEST(NeuralPriorTest, Swin3DOnnxInferenceEvaluatesObservationField) {
    if (!inv::NeuralPriorInference::is_available()) {
        GTEST_SKIP() << "ONNX Runtime support is not compiled into Mod3D (MOD3D_HAS_ONNX not enabled), skipping test.";
    }
    std::string model_path = inv::NeuralPriorInference::default_model_path();
    if (model_path.empty()) {
        GTEST_SKIP() << "Swin3D ONNX model files (.onnx / .onnx.data) not found in search paths, skipping test.";
    }

    const std::size_t nx = 16, ny = 16, nz = 8;
    std::vector<double> obs(nx * ny, 0.0);
    for (std::size_t ix = 0; ix < nx; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            double dx = static_cast<double>(ix) - 8.0;
            double dy = static_cast<double>(iy) - 8.0;
            obs[ix * ny + iy] = 3.0 * std::exp(-(dx * dx + dy * dy) / 8.0);
        }
    }

    inv::VoxelGrid<double> prior;
    std::string err;
    std::vector<double> surf_depth(nx * ny, 60.0); // 60 m terrain depth: layer iz=0 (centre 25 m) is above terrain
    bool ok = inv::NeuralPriorInference::predict(obs, nx, ny, nz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0, prior, err, model_path, surf_depth);
    ASSERT_TRUE(ok) << "Error: " << err;
    EXPECT_EQ(prior.nx(), nx);
    EXPECT_EQ(prior.ny(), ny);
    EXPECT_EQ(prior.nz(), nz);
    EXPECT_EQ(prior.total_cells(), nx * ny * nz);
    EXPECT_GT(prior.max_value(), 0.0);
    for (std::size_t ix = 0; ix < nx; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            EXPECT_DOUBLE_EQ(prior(ix, iy, 0), 0.0); // strictly masked above relief
        }
    }

    // Negative anomaly (cavity) produces negative density contrast below terrain
    std::vector<double> cav_obs(nx * ny, 0.0);
    for (std::size_t i = 0; i < nx * ny; ++i) cav_obs[i] = -obs[i];
    inv::VoxelGrid<double> cav_prior;
    ASSERT_TRUE(inv::NeuralPriorInference::predict(cav_obs, nx, ny, nz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0, cav_prior, err, model_path, surf_depth));
    EXPECT_LT(cav_prior.min_value(), 0.0);
}

TEST(NeuralPriorTest, ComputeClearanceColsSemanticsAndFallback) {
    // Empty obs_z_cols signals scalar fallback (returns empty)
    EXPECT_TRUE(inv::NeuralPriorInference::compute_clearance_cols({}, {10.0, 20.0}, 0.35).empty());

    // FlightElevation / ElevationGrid semantics: clearance = max(0.0, surf - obs_z)
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> obs_z = {-100.0, 50.0, 120.0, qnan};
    const std::vector<double> surf  = {  50.0, 80.0,  90.0, 40.0};
    const auto clr = inv::NeuralPriorInference::compute_clearance_cols(obs_z, surf, 2.5);
    ASSERT_EQ(clr.size(), 4u);
    EXPECT_DOUBLE_EQ(clr[0], 150.0); // 50 - (-100)
    EXPECT_DOUBLE_EQ(clr[1],  30.0); // 80 - 50
    EXPECT_DOUBLE_EQ(clr[2],   0.0); // underground obs_z > surf clamped to 0.0
    EXPECT_DOUBLE_EQ(clr[3],   2.5); // non-finite obs_z uses fallback

    // Empty surface_depth_cols assumes flat surface at z = 0
    const auto clr_flat = inv::NeuralPriorInference::compute_clearance_cols({-45.0, 10.0}, {});
    ASSERT_EQ(clr_flat.size(), 2u);
    EXPECT_DOUBLE_EQ(clr_flat[0], 45.0);
    EXPECT_DOUBLE_EQ(clr_flat[1],  0.0);
}

TEST(NeuralPriorTest, BuildInputTensor2DClearanceAndCeiling8) {
    const std::size_t nx = 16, ny = 16, nz = 32;
    const std::size_t kC = 5, kNx = 64, kNy = 64, kNz = 32;
    const std::size_t plane_n = kNx * kNy;
    const std::vector<double> obs(nx * ny, 1.0);
    std::string err;

    // 1. Scalar fallback preserves canonical ceiling 8.0 (400 m at dxy_canon = 50 m)
    std::vector<float> buf;
    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 200.0, 200.0, 50.0, kC, kNx, kNy, kNz, buf, err, {}, 250.0));
    ASSERT_EQ(buf.size(), kC * plane_n);
    EXPECT_NEAR(buf[4 * plane_n], 5.0f, 1e-6f); // 250 / 50 = 5.0 (> old 4.0 clamp)

    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 200.0, 200.0, 50.0, kC, kNx, kNy, kNz, buf, err, {}, 500.0));
    EXPECT_NEAR(buf[4 * plane_n], 8.0f, 1e-6f); // clamped at 8.0

    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 200.0, 200.0, 50.0, kC, kNx, kNy, kNz, buf, err, {}, -5.0));
    EXPECT_NEAR(buf[4 * plane_n], 0.0f, 1e-6f); // negative clamped to 0.0

    // 2. 2D spatial clearance resampling onto (64, 64) with ceiling 8.0 and [0, 8] bounds
    std::vector<double> clr_2d(nx * ny, 0.0);
    for (std::size_t ix = 0; ix < nx; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            clr_2d[ix * ny + iy] = 40.0 * static_cast<double>(ix) + 10.0 * static_cast<double>(iy) - 20.0;
        }
    }
    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 200.0, 200.0, 50.0, kC, kNx, kNy, kNz, buf, err, {}, 0.35, {}, clr_2d));
    const float* ch4 = buf.data() + 4 * plane_n;
    EXPECT_NEAR(ch4[0 * kNy + 0], 0.0f, 1e-6f);               // -20 m -> 0.0
    EXPECT_NEAR(ch4[63 * kNy + 0], 8.0f, 1e-6f);              // 580 m -> 11.6 -> clamped 8.0
    EXPECT_NEAR(ch4[21 * kNy + 21], 4.6f, 1e-5f);             // exact (5,5): 230 / 50 = 4.6
    EXPECT_NEAR(ch4[14 * kNy + 21], 3.2666667f, 1e-5f);       // bilinear interp between (3,5)=3.0 and (4,5)=3.8
    for (std::size_t i = 0; i < plane_n; ++i) {
        EXPECT_GE(ch4[i], 0.0f);
        EXPECT_LE(ch4[i], 8.0f);
    }

    // 3. Non-50m grid spacing (64x64 at 100 m -> dxy_canon = 100 m) scales channel 4 by dxy_canon
    const std::vector<double> obs64(64 * 64, 1.0);
    const std::vector<double> clr64(64 * 64, 300.0);
    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs64, 64, 64, nz, 100.0, 100.0, 50.0, kC, kNx, kNy, kNz, buf, err, {}, 0.35, {}, clr64));
    EXPECT_NEAR(buf[4 * plane_n], 3.0f, 1e-6f);

    // 4. Mismatched non-empty obs_clearance_cols size is rejected cleanly
    EXPECT_FALSE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 200.0, 200.0, 50.0, kC, kNx, kNy, kNz, buf, err, {}, 0.35, {}, {1.0, 2.0}));
    EXPECT_FALSE(err.empty());
}

TEST(NeuralPriorTest, BuildInputTensor6ChDetrendMode) {
    const std::size_t nx = 16, ny = 16, nz = 32;
    const std::size_t kC = 6, kNx = 64, kNy = 64, kNz = 32;
    const std::size_t plane_n = kNx * kNy;
    const std::vector<double> obs(nx * ny, 1.0);
    std::vector<float> buf;
    std::string err;

    struct Case { int mode; float expected; };
    for (const auto& tc : {Case{0, 0.0f}, Case{1, 0.33f}, Case{2, 0.67f}, Case{3, 1.0f}}) {
        ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
            obs, nx, ny, nz, 200.0, 200.0, 50.0, kC, kNx, kNy, kNz, buf, err,
            {}, 0.35, {}, {}, tc.mode));
        ASSERT_EQ(buf.size(), kC * plane_n);
        for (std::size_t i = 0; i < plane_n; ++i) {
            EXPECT_NEAR(buf[5 * plane_n + i], tc.expected, 1e-6f);
        }
    }
    // Default detrend_mode matches BorderPlanar (1.0f)
    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 200.0, 200.0, 50.0, kC, kNx, kNy, kNz, buf, err));
    EXPECT_NEAR(buf[5 * plane_n], 1.0f, 1e-6f);
}

TEST(NeuralPriorTest, BuildInputTensor13ChV13FTG) {
    const std::size_t nx = 64, ny = 64, nz = 32;
    const std::size_t kC = 13, kNx = 64, kNy = 64, kNz = 32;
    const std::size_t plane_n = kNx * kNy;
    const std::vector<double> obs(nx * ny, 2.0);
    const std::vector<double> surf(nx * ny, 160.0); // 160 / (32 * 50) = 0.10
    std::vector<float> buf6, buf13;
    std::string err;

    // 1. gz-only on kC=13: channels 0..5 match kC=6 bit-for-bit, channels 6..12 strictly zero
    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 50.0, 50.0, 50.0, 6, kNx, kNy, kNz, buf6, err, surf, 0.35, {}, {}, 3));
    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 50.0, 50.0, 50.0, kC, kNx, kNy, kNz, buf13, err, surf, 0.35, {}, {}, 3));
    ASSERT_EQ(buf13.size(), kC * plane_n);
    for (std::size_t i = 0; i < 6 * plane_n; ++i) {
        EXPECT_FLOAT_EQ(buf13[i], buf6[i]);
    }
    for (std::size_t i = 6 * plane_n; i < kC * plane_n; ++i) {
        EXPECT_FLOAT_EQ(buf13[i], 0.0f);
    }

    // 2. FTG-only (obs_cols empty) at non-canonical 200 m spacing:
    //    FTG Eötvös channels 6..10 MUST stay unscaled (length-scale invariant G*rho ~ L^0),
    //    gz channels (0, 2, 4, 5) MUST be zero, terrain (1) & log_aspect (3) MUST be active.
    inv::NeuralPriorInference::FtgInputCols ftg;
    ftg.g_zz.assign(nx * ny, 45.0);
    ftg.g_xz.assign(nx * ny, -18.0);
    ftg.g_yz.assign(nx * ny, 12.5);
    ftg.g_uv.assign(nx * ny, -7.25);
    ftg.g_xy.assign(nx * ny, 9.75);
    ftg.valid_cols.assign(nx * ny, 1);
    ftg.valid_cols[0] = 0; // test station void masking
    ftg.height_m = 100.0;  // 100 / 200 = 0.50 canonical clearance

    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        {}, nx, ny, nz, 200.0, 200.0, 100.0, kC, kNx, kNy, kNz, buf13, err, surf, 0.35, {}, {}, 3, ftg));
    EXPECT_FLOAT_EQ(buf13[0 * plane_n + 1], 0.0f);
    EXPECT_NEAR(buf13[1 * plane_n + 1], 0.05f, 1e-6f); // 160 / (32 * 100) = 0.05
    EXPECT_FLOAT_EQ(buf13[2 * plane_n + 1], 0.0f);
    EXPECT_NEAR(buf13[3 * plane_n + 1], std::log(0.5f), 1e-5f); // log(100 / 200)
    EXPECT_FLOAT_EQ(buf13[4 * plane_n + 1], 0.0f);
    EXPECT_FLOAT_EQ(buf13[5 * plane_n + 1], 0.0f);
    // Station 0 masked out -> 0.0; station 1 unscaled Eötvös
    EXPECT_FLOAT_EQ(buf13[6 * plane_n + 0], 0.0f);
    EXPECT_FLOAT_EQ(buf13[11 * plane_n + 0], 0.0f);
    EXPECT_NEAR(buf13[6 * plane_n + 1], 45.0f, 1e-6f);
    EXPECT_NEAR(buf13[7 * plane_n + 1], -18.0f, 1e-6f);
    EXPECT_NEAR(buf13[8 * plane_n + 1], 12.5f, 1e-6f);
    EXPECT_NEAR(buf13[9 * plane_n + 1], -7.25f, 1e-6f);
    EXPECT_NEAR(buf13[10 * plane_n + 1], 9.75f, 1e-6f);
    EXPECT_FLOAT_EQ(buf13[11 * plane_n + 1], 1.0f);
    EXPECT_NEAR(buf13[12 * plane_n + 1], 0.5f, 1e-6f);

    // 3. Joint gz + FTG at 100 m spacing with independent 2D FTG clearance:
    //    gz scaled by 50 / 100 = 0.5x -> 1.0 mGal, FTG unscaled -> 45.0 E, clearances independent.
    ftg.valid_cols.clear();
    ftg.clearance_cols.assign(nx * ny, 120.0); // 120 / 100 = 1.2
    ASSERT_TRUE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 100.0, 100.0, 50.0, kC, kNx, kNy, kNz, buf13, err, surf, 0.35, {}, {}, 2, ftg));
    EXPECT_NEAR(buf13[0 * plane_n], 1.0f, 1e-6f);        // 2.0 * (50 / 100)
    EXPECT_FLOAT_EQ(buf13[2 * plane_n], 1.0f);           // gz valid
    EXPECT_NEAR(buf13[4 * plane_n], 0.0035f, 1e-6f);     // 0.35 / 100
    EXPECT_NEAR(buf13[5 * plane_n], 0.67f, 1e-6f);       // planar_ramp
    EXPECT_NEAR(buf13[6 * plane_n], 45.0f, 1e-6f);       // unscaled Eötvös
    EXPECT_FLOAT_EQ(buf13[11 * plane_n], 1.0f);          // FTG valid
    EXPECT_NEAR(buf13[12 * plane_n], 1.2f, 1e-6f);       // 120 / 100

    // 4. Error validation: neither modality provided, or mismatched FTG grid size
    EXPECT_FALSE(inv::NeuralPriorInference::build_input_tensor(
        {}, nx, ny, nz, 50.0, 50.0, 50.0, kC, kNx, kNy, kNz, buf13, err));
    EXPECT_FALSE(err.empty());
    inv::NeuralPriorInference::FtgInputCols bad_ftg;
    bad_ftg.g_zz = {1.0, 2.0};
    EXPECT_FALSE(inv::NeuralPriorInference::build_input_tensor(
        obs, nx, ny, nz, 50.0, 50.0, 50.0, kC, kNx, kNy, kNz, buf13, err, {}, 0.35, {}, {}, 3, bad_ftg));
    EXPECT_FALSE(err.empty());
}

TEST(NeuralPriorTest, DecodeLogVarMatchesCalibratedGaussianSigma) {
    const std::size_t kNx = 4, kNy = 4, kNz = 4;
    const std::vector<float> rho_raw(kNz * kNx * kNy, 0.25f);
    std::vector<float> lv_raw(kNz * kNx * kNy, 0.0f);

    // Populate distinct log_var values including clamping bounds [-8, 4] and NaN guard
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float test_lvs[] = {-12.0f, -8.0f, -2.0f, 0.0f, 2.0f, 4.0f, 8.0f, qnan};
    for (std::size_t i = 0; i < lv_raw.size(); ++i) {
        lv_raw[i] = test_lvs[i % 8];
    }

    // 1. Exact grid match: sigma = exp(0.5 * clamp(log_var, -8, 4)) below surface, 0 above surface
    std::vector<double> surf_exact(kNx * kNy, 60.0); // iz=0 centre 25 m < 60 m -> air
    inv::VoxelGrid<double> out_rho, out_sigma;
    inv::NeuralPriorInference::decode_output_volumes(
        rho_raw.data(), lv_raw.data(), kNx, kNy, kNz,
        kNx, kNy, kNz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0,
        surf_exact, out_rho, &out_sigma);

    for (std::size_t ix = 0; ix < kNx; ++ix) {
        for (std::size_t iy = 0; iy < kNy; ++iy) {
            EXPECT_DOUBLE_EQ(out_rho(ix, iy, 0), 0.0);
            EXPECT_DOUBLE_EQ(out_sigma(ix, iy, 0), 0.0);
            for (std::size_t iz = 1; iz < kNz; ++iz) {
                EXPECT_NEAR(out_rho(ix, iy, iz), 0.25, 1e-6);
                const float raw_lv = lv_raw[(iz * kNx + ix) * kNy + iy];
                const double expected_sig = std::isfinite(raw_lv)
                                                ? std::exp(0.5 * std::clamp(static_cast<double>(raw_lv), -8.0, 4.0))
                                                : 1.0;
                EXPECT_NEAR(out_sigma(ix, iy, iz), expected_sig, 1e-6);
            }
        }
    }

    // 2. Upsampled target grid: variance-domain trilinear interpolation remains finite & bounded
    std::vector<double> surf_up(8 * 8, 60.0);
    inv::VoxelGrid<double> up_rho, up_sigma;
    inv::NeuralPriorInference::decode_output_volumes(
        rho_raw.data(), lv_raw.data(), kNx, kNy, kNz,
        8, 8, 8, 0.0, 0.0, 0.0, 25.0, 25.0, 25.0,
        surf_up, up_rho, &up_sigma);
    const double sig_min = std::exp(-4.0) - 1e-6;
    const double sig_max = std::exp(2.0) + 1e-6;
    for (std::size_t ix = 0; ix < 8; ++ix) {
        for (std::size_t iy = 0; iy < 8; ++iy) {
            for (std::size_t iz = 0; iz < 8; ++iz) {
                if ((static_cast<double>(iz) + 0.5) * 25.0 < 60.0) {
                    EXPECT_DOUBLE_EQ(up_sigma(ix, iy, iz), 0.0);
                } else {
                    EXPECT_TRUE(std::isfinite(up_sigma(ix, iy, iz)));
                    EXPECT_GE(up_sigma(ix, iy, iz), sig_min);
                    EXPECT_LE(up_sigma(ix, iy, iz), sig_max);
                }
            }
        }
    }

    // 3. Missing log_var output leaves out_sigma_grid empty
    inv::NeuralPriorInference::decode_output_volumes(
        rho_raw.data(), nullptr, kNx, kNy, kNz,
        kNx, kNy, kNz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0,
        surf_exact, out_rho, &out_sigma);
    EXPECT_TRUE(out_sigma.data().empty());
}

TEST(NeuralPriorTest, Swin3DOnnx2DClearanceAndUncertainty) {
    if (!inv::NeuralPriorInference::is_available()) {
        GTEST_SKIP() << "ONNX Runtime support is not compiled into Mod3D (MOD3D_HAS_ONNX not enabled), skipping test.";
    }
    std::string model_path = inv::NeuralPriorInference::default_model_path();
    if (model_path.empty()) {
        GTEST_SKIP() << "Swin3D ONNX model files (.onnx / .onnx.data) not found in search paths, skipping test.";
    }

    const std::size_t nx = 16, ny = 16, nz = 8;
    std::vector<double> obs(nx * ny, 0.0);
    std::vector<double> surf_depth(nx * ny, 60.0);
    std::vector<char> valid(nx * ny, 1);
    std::vector<double> clr_uniform(nx * ny, 0.35);
    std::vector<double> clr_2d(nx * ny, 0.35);
    for (std::size_t ix = 0; ix < nx; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            const double dx = static_cast<double>(ix) - 8.0;
            const double dy = static_cast<double>(iy) - 8.0;
            obs[ix * ny + iy] = 3.0 * std::exp(-(dx * dx + dy * dy) / 8.0);
            surf_depth[ix * ny + iy] = 60.0 + 15.0 * std::sin(0.3 * static_cast<double>(ix));
            // Simulate FlightElevation / ElevationGrid clearance profile (10 m over ridge -> 120 m over valley)
            clr_2d[ix * ny + iy] = 10.0 + 110.0 * static_cast<double>(iy) / static_cast<double>(ny - 1);
        }
    }

    inv::VoxelGrid<double> p_scalar, p_uniform, p_2d;
    inv::VoxelGrid<double> s_scalar, s_uniform, s_2d;
    std::string err;

    ASSERT_TRUE(inv::NeuralPriorInference::predict(
        obs, nx, ny, nz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0,
        p_scalar, err, model_path, surf_depth, &s_scalar, 0.35, valid)) << err;
    ASSERT_TRUE(inv::NeuralPriorInference::predict(
        obs, nx, ny, nz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0,
        p_uniform, err, model_path, surf_depth, &s_uniform, 0.35, valid, clr_uniform)) << err;
    ASSERT_TRUE(inv::NeuralPriorInference::predict(
        obs, nx, ny, nz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0,
        p_2d, err, model_path, surf_depth, &s_2d, 0.35, valid, clr_2d)) << err;

    // Uniform 2D clearance matches scalar obs_height_m
    ASSERT_EQ(p_scalar.total_cells(), p_uniform.total_cells());
    for (std::size_t i = 0; i < p_scalar.total_cells(); ++i) {
        EXPECT_NEAR(p_uniform[i], p_scalar[i], 1e-5);
    }

    // Legacy 2-channel ONNX checkpoints ignore channel 4 and omit log_var_volume; when a v5/v6
    // 5-channel checkpoint with calibrated uncertainty is loaded, verify 2D modulation + sigma bounds.
    if (!s_2d.data().empty()) {
        double max_diff_2d = 0.0;
        for (std::size_t i = 0; i < p_scalar.total_cells(); ++i) {
            max_diff_2d = std::max(max_diff_2d, std::abs(p_2d[i] - p_scalar[i]));
        }
        EXPECT_GT(max_diff_2d, 1e-4);

        ASSERT_EQ(s_2d.total_cells(), p_2d.total_cells());
        const double sig_min = std::exp(-4.0) - 1e-6;
        const double sig_max = std::exp(2.0) + 1e-6;
        for (std::size_t ix = 0; ix < nx; ++ix) {
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double surf = surf_depth[ix * ny + iy];
                for (std::size_t iz = 0; iz < nz; ++iz) {
                    if ((static_cast<double>(iz) + 0.5) * 50.0 < surf) {
                        EXPECT_DOUBLE_EQ(p_2d(ix, iy, iz), 0.0);
                        EXPECT_DOUBLE_EQ(s_2d(ix, iy, iz), 0.0);
                    } else {
                        EXPECT_TRUE(std::isfinite(s_2d(ix, iy, iz)));
                        EXPECT_GE(s_2d(ix, iy, iz), sig_min);
                        EXPECT_LE(s_2d(ix, iy, iz), sig_max);
                    }
                }
            }
        }
    }
}

namespace {

void pb_varint(std::vector<std::uint8_t>& out, std::uint64_t v) {
    do {
        std::uint8_t b = static_cast<std::uint8_t>(v & 0x7fu);
        v >>= 7;
        if (v != 0) b = static_cast<std::uint8_t>(b | 0x80u);
        out.push_back(b);
    } while (v != 0);
}

void pb_u64(std::vector<std::uint8_t>& out, std::uint32_t field, std::uint64_t v) {
    pb_varint(out, static_cast<std::uint64_t>(field) << 3);
    pb_varint(out, v);
}

void pb_bytes(std::vector<std::uint8_t>& out, std::uint32_t field, const void* p, std::size_t n) {
    pb_varint(out, (static_cast<std::uint64_t>(field) << 3) | 2u);
    pb_varint(out, n);
    const auto* b = static_cast<const std::uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}

void pb_str(std::vector<std::uint8_t>& out, std::uint32_t field, const std::string& s) {
    pb_bytes(out, field, s.data(), s.size());
}

void pb_msg(std::vector<std::uint8_t>& out, std::uint32_t field, const std::vector<std::uint8_t>& msg) {
    pb_bytes(out, field, msg.data(), msg.size());
}

std::vector<std::uint8_t> make_value_info_f32(const std::string& name, const std::vector<int64_t>& dims) {
    std::vector<std::uint8_t> shape;
    for (int64_t d : dims) {
        std::vector<std::uint8_t> dim;
        pb_u64(dim, 1, static_cast<std::uint64_t>(d));
        pb_msg(shape, 1, dim);
    }
    std::vector<std::uint8_t> tensor_t;
    pb_u64(tensor_t, 1, 1); // FLOAT = 1
    pb_msg(tensor_t, 2, shape);
    std::vector<std::uint8_t> tp;
    pb_msg(tp, 1, tensor_t);
    std::vector<std::uint8_t> vi;
    pb_str(vi, 1, name);
    pb_msg(vi, 2, tp);
    return vi;
}

std::vector<std::uint8_t> make_tensor_f32(const std::string& name,
                                          const std::vector<int64_t>& dims,
                                          const std::vector<float>& vals) {
    std::vector<std::uint8_t> t;
    for (int64_t d : dims) pb_u64(t, 1, static_cast<std::uint64_t>(d));
    pb_u64(t, 2, 1); // FLOAT
    pb_str(t, 8, name);
    std::vector<std::uint8_t> raw(vals.size() * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    pb_bytes(t, 9, raw.data(), raw.size());
    return t;
}

std::vector<std::uint8_t> make_tensor_i64(const std::string& name,
                                          const std::vector<int64_t>& dims,
                                          const std::vector<int64_t>& vals) {
    std::vector<std::uint8_t> t;
    for (int64_t d : dims) pb_u64(t, 1, static_cast<std::uint64_t>(d));
    pb_u64(t, 2, 7); // INT64
    pb_str(t, 8, name);
    std::vector<std::uint8_t> raw(vals.size() * sizeof(int64_t));
    for (std::size_t i = 0; i < vals.size(); ++i) {
        std::uint64_t u = static_cast<std::uint64_t>(vals[i]);
        for (int b = 0; b < 8; ++b) {
            raw[i * 8 + b] = static_cast<std::uint8_t>((u >> (8 * b)) & 0xffu);
        }
    }
    pb_bytes(t, 9, raw.data(), raw.size());
    return t;
}

std::vector<std::uint8_t> make_node(const std::vector<std::string>& inputs,
                                    const std::vector<std::string>& outputs,
                                    const std::string& op_type) {
    std::vector<std::uint8_t> n;
    for (const auto& s : inputs) pb_str(n, 1, s);
    for (const auto& s : outputs) pb_str(n, 2, s);
    pb_str(n, 4, op_type);
    return n;
}

bool write_synthetic_v6_onnx(const std::filesystem::path& path) {
    // 5-channel (1,5,4,4) -> Conv+Reshape -> density_volume (1,1,2,4,4) & log_var_volume (1,1,2,4,4)
    std::vector<std::uint8_t> graph;
    pb_msg(graph, 1, make_node({"observation_field", "w_rho", "b_rho"}, {"conv_rho"}, "Conv"));
    pb_msg(graph, 1, make_node({"conv_rho", "out_shape"}, {"density_volume"}, "Reshape"));
    pb_msg(graph, 1, make_node({"observation_field", "w_lv", "b_lv"}, {"conv_lv"}, "Conv"));
    pb_msg(graph, 1, make_node({"conv_lv", "out_shape"}, {"log_var_volume"}, "Reshape"));
    pb_str(graph, 2, "v6_synthetic_5ch");

    const std::vector<float> w_rho = {
        0.1f, 0.0f, 0.0f, 0.0f, 1.0f,
        0.2f, 0.0f, 0.0f, 0.0f, 2.0f,
    };
    const std::vector<float> b_rho = {0.0f, 0.0f};
    const std::vector<float> w_lv(10, 0.0f);
    const std::vector<float> b_lv = {-2.0f, 1.0f};
    const std::vector<int64_t> out_shape = {1, 1, 2, 4, 4};

    pb_msg(graph, 5, make_tensor_f32("w_rho", {2, 5, 1, 1}, w_rho));
    pb_msg(graph, 5, make_tensor_f32("b_rho", {2}, b_rho));
    pb_msg(graph, 5, make_tensor_f32("w_lv", {2, 5, 1, 1}, w_lv));
    pb_msg(graph, 5, make_tensor_f32("b_lv", {2}, b_lv));
    pb_msg(graph, 5, make_tensor_i64("out_shape", {5}, out_shape));

    pb_msg(graph, 11, make_value_info_f32("observation_field", {1, 5, 4, 4}));
    pb_msg(graph, 12, make_value_info_f32("density_volume", {1, 1, 2, 4, 4}));
    pb_msg(graph, 12, make_value_info_f32("log_var_volume", {1, 1, 2, 4, 4}));

    std::vector<std::uint8_t> opset;
    pb_u64(opset, 2, 13);

    std::vector<std::uint8_t> model;
    pb_u64(model, 1, 7); // ir_version = 7
    pb_msg(model, 7, graph);
    pb_msg(model, 8, opset);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
    return static_cast<bool>(ofs);
}

} // namespace

TEST(NeuralPriorTest, Swin3DOnnx5ChannelClearanceAndLogVarEndToEnd) {
    if (!inv::NeuralPriorInference::is_available()) {
        GTEST_SKIP() << "ONNX Runtime support is not compiled into Mod3D (MOD3D_HAS_ONNX not enabled), skipping test.";
    }
    const std::filesystem::path onnx_path =
        std::filesystem::temp_directory_path() / "mod3d_test_v6_5ch_logvar.onnx";
    ASSERT_TRUE(write_synthetic_v6_onnx(onnx_path));
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{onnx_path};

    const std::size_t nx = 4, ny = 4, nz = 2;
    const std::vector<double> obs(nx * ny, 1.0);
    std::vector<double> surf_depth(nx * ny, 10.0);
    // Top half (ix < 2): surface depth = 30 m -> layer iz=0 (centre 25 m) is above terrain -> masked 0
    for (std::size_t ix = 0; ix < 2; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) surf_depth[ix * ny + iy] = 30.0;
    }
    // Varying 2D clearance along iy: [0, 200, 350, 500] m; with dxy_canon=50 m, ch4=[0.0, 4.0, 7.0, 8.0]
    std::vector<double> clr_2d(nx * ny, 0.0);
    const double clr_by_y[4] = {0.0, 200.0, 350.0, 500.0};
    for (std::size_t ix = 0; ix < nx; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) clr_2d[ix * ny + iy] = clr_by_y[iy];
    }

    inv::VoxelGrid<double> rho_scalar, rho_uniform, rho_2d;
    inv::VoxelGrid<double> sig_scalar, sig_uniform, sig_2d;
    std::string err;

    ASSERT_TRUE(inv::NeuralPriorInference::predict(
        obs, nx, ny, nz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0,
        rho_scalar, err, onnx_path.string(), surf_depth, &sig_scalar, 0.35)) << err;
    const std::vector<double> clr_uniform(nx * ny, 0.35);
    ASSERT_TRUE(inv::NeuralPriorInference::predict(
        obs, nx, ny, nz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0,
        rho_uniform, err, onnx_path.string(), surf_depth, &sig_uniform, 0.35, {}, clr_uniform)) << err;
    ASSERT_TRUE(inv::NeuralPriorInference::predict(
        obs, nx, ny, nz, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0,
        rho_2d, err, onnx_path.string(), surf_depth, &sig_2d, 0.35, {}, clr_2d)) << err;

    // 1. Scalar obs_height_m == uniform 2D clearance
    ASSERT_EQ(rho_scalar.total_cells(), rho_uniform.total_cells());
    for (std::size_t i = 0; i < rho_scalar.total_cells(); ++i) {
        EXPECT_NEAR(rho_uniform[i], rho_scalar[i], 1e-5);
        EXPECT_NEAR(sig_uniform[i], sig_scalar[i], 1e-5);
    }

    // 2. End-to-end 2D clearance channel 4 modulation & v6 ceiling 8.0 (350 m vs 200 m vs 500 m capped)
    ASSERT_FALSE(sig_2d.data().empty());
    for (std::size_t iy = 0; iy < ny; ++iy) {
        const double expected_ch4 = std::min(clr_by_y[iy] / 50.0, 8.0);
        EXPECT_DOUBLE_EQ(rho_2d(0, iy, 0), 0.0);
        EXPECT_DOUBLE_EQ(sig_2d(0, iy, 0), 0.0);
        EXPECT_NEAR(rho_2d(2, iy, 0), 0.1 + 1.0 * expected_ch4, 1e-4);
        EXPECT_NEAR(rho_2d(2, iy, 1), 0.2 + 2.0 * expected_ch4, 1e-4);
        EXPECT_NEAR(sig_2d(2, iy, 0), std::exp(-1.0), 1e-4);
        EXPECT_NEAR(sig_2d(2, iy, 1), std::exp(0.5), 1e-4);
        EXPECT_NEAR(sig_2d(0, iy, 1), std::exp(0.5), 1e-4);
    }
    // 350 m (ch4=7.0) strictly separates from old 200 m (4.0) cap and from 500 m (capped at 8.0)
    EXPECT_NEAR(rho_2d(2, 2, 1) - rho_2d(2, 1, 1), 6.0, 1e-4);
    EXPECT_NEAR(rho_2d(2, 3, 1) - rho_2d(2, 2, 1), 2.0, 1e-4);
}

TEST(SensitivityKernelTest, PfldInterfaceMeshWithDeepReliefTopographyMatchesSubsurface) {
    // Regression test for Mod3D projects where zDomainTop > surface relief so zs > 0.5 * dz.
    // Specifically: 8x8x6 grid with z0 = 0, dz = 50 m, and flat surface relief at depth zs = 100 m
    // (so layers iz = 0 and iz = 1 are air above the DEM, and iz_top = 2 is the topmost active layer).
    inv::GridGeometry g_deep{8, 8, 6, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0};
    std::vector<double> topo_deep(9 * 9, 100.0);
    std::vector<char> active_deep(g_deep.cells(), 1);
    for (std::size_t ix = 0; ix < 8; ++ix)
        for (std::size_t iy = 0; iy < 8; ++iy)
            for (std::size_t iz = 0; iz < 2; ++iz)
                active_deep[g_deep.cell_index(ix, iy, iz)] = 0;

    // Equivalent 8x8x4 grid starting directly at z0 = 100 m with flat surface at zs = 100 m.
    inv::GridGeometry g_ref{8, 8, 4, 0.0, 0.0, 100.0, 50.0, 50.0, 50.0};
    std::vector<double> topo_ref(9 * 9, 100.0);

    std::vector<inv::Point3D<double>> obs;
    for (std::size_t ix = 0; ix < 8; ++ix)
        for (std::size_t iy = 0; iy < 8; ++iy)
            obs.emplace_back(g_deep.xc(ix), g_deep.yc(iy), 90.0); // 10 m above surface at z = 100 m

    inv::PfldInterfaceMeshOperator op_deep(g_deep, obs, topo_deep);
    op_deep.set_active(active_deep);
    inv::PfldInterfaceMeshOperator op_ref(g_ref, obs, topo_ref);

    std::vector<double> m_deep(g_deep.cells(), 0.0);
    std::vector<double> m_ref(g_ref.cells(), 0.0);
    for (std::size_t ix = 2; ix < 6; ++ix)
        for (std::size_t iy = 2; iy < 6; ++iy)
            for (std::size_t iz = 0; iz < 2; ++iz) {
                m_deep[g_deep.cell_index(ix, iy, iz + 2)] = 0.5;
                m_ref[g_ref.cell_index(ix, iy, iz)] = 0.5;
            }

    std::vector<double> gz_deep, gz_ref;
    op_deep.apply(m_deep, gz_deep);
    op_ref.apply(m_ref, gz_ref);

    ASSERT_EQ(gz_deep.size(), gz_ref.size());
    for (std::size_t i = 0; i < gz_deep.size(); ++i) {
        EXPECT_GT(gz_deep[i], 0.0);
        EXPECT_NEAR(gz_deep[i], gz_ref[i], 1e-9);
    }
}

TEST(FocusingInversionTest, ConstantShiftAndPlanarTrendEliminatedFromComputedField) {
    // 16 x 16 x 8 grid with a 4x4x3 prism of 0.4 g/cm^3
    inv::InversionConfig c;
    c.nx = 16; c.ny = 16; c.nz = 8;
    c.dx = c.dy = c.dz = 50.0;
    c.use_fft_solver_benchmark = false; // Primary pfld::InterfaceMesh operator
    c.noise_rel = 0.02;

    inv::VoxelGrid<double> truth(16, 16, 8, 0, 0, 0, 50, 50, 50, 0.0);
    for (size_t ix = 6; ix < 10; ++ix)
        for (size_t iy = 6; iy < 10; ++iy)
            for (size_t iz = 1; iz < 4; ++iz)
                truth(ix, iy, iz) = 0.4;

    inv::GridGeometry g{16, 16, 8, 0, 0, 0, 50, 50, 50};
    std::vector<inv::Point3D<double>> obs;
    for (size_t ix = 0; ix < 16; ++ix)
        for (size_t iy = 0; iy < 16; ++iy)
            obs.emplace_back(g.xc(ix), g.yc(iy), -c.obs_height);
    inv::PfldInterfaceMeshOperator op(g, obs);
    std::vector<double> d_clean;
    op.apply(truth.data(), d_clean);

    // 1. Baseline inversion without shift
    c.background_trend_mode = static_cast<int>(inv::BackgroundTrendMode::ConstantShift);
    inv::VoxelGrid<double> model_base;
    inv::InversionStats stats_base;
    std::vector<double> gz_base;
    ASSERT_TRUE(inv::InversionEngine(c).invert_columns(d_clean, model_base, stats_base, {}, {}, nullptr, &gz_base));

    // 2. Add a +25.0 mGal constant DC offset to the observed gravity data
    const double dc_offset = 25.0;
    std::vector<double> d_shifted = d_clean;
    for (double& v : d_shifted) v += dc_offset;

    inv::VoxelGrid<double> model_shifted;
    inv::InversionStats stats_shifted;
    std::vector<double> gz_shifted;
    ASSERT_TRUE(inv::InversionEngine(c).invert_columns(d_shifted, model_shifted, stats_shifted, {}, {}, nullptr, &gz_shifted));

    // Recovered 3D density model must be invariant to constant datum shift (within CG tolerance)!
    for (std::size_t i = 0; i < model_base.total_cells(); ++i) {
        EXPECT_NEAR(model_shifted[i], model_base[i], 5e-4);
    }
    EXPECT_NEAR(stats_shifted.baseline_shift_mgal - stats_base.baseline_shift_mgal, dc_offset, 1e-4);

    // Computed field gz_shifted must have zero mean residual against d_shifted
    ASSERT_EQ(gz_shifted.size(), d_shifted.size());
    double mean_residual = 0.0;
    for (std::size_t i = 0; i < gz_shifted.size(); ++i) {
        mean_residual += (gz_shifted[i] - d_shifted[i]);
    }
    mean_residual /= static_cast<double>(gz_shifted.size());
    EXPECT_NEAR(mean_residual, 0.0, 1e-9);
    EXPECT_GT(model_shifted.max_value(), 0.25);

    // 3. Add a planar regional ramp (+25 mGal + 2.0 mGal/km * x - 1.5 mGal/km * y) and invert with PlanarRamp
    c.background_trend_mode = static_cast<int>(inv::BackgroundTrendMode::PlanarRamp);
    const double xm = 0.5 * 16.0 * 50.0;
    const double ym = 0.5 * 16.0 * 50.0;
    std::vector<double> d_ramp = d_clean;
    for (size_t ix = 0; ix < 16; ++ix) {
        for (size_t iy = 0; iy < 16; ++iy) {
            d_ramp[ix * 16 + iy] += dc_offset + 0.002 * (g.xc(ix) - xm) - 0.0015 * (g.yc(iy) - ym);
        }
    }
    inv::VoxelGrid<double> model_ramp;
    inv::InversionStats stats_ramp;
    std::vector<double> gz_ramp;
    ASSERT_TRUE(inv::InversionEngine(c).invert_columns(d_ramp, model_ramp, stats_ramp, {}, {}, nullptr, &gz_ramp));

    double mean_res_ramp = 0.0;
    for (std::size_t i = 0; i < gz_ramp.size(); ++i) {
        mean_res_ramp += (gz_ramp[i] - d_ramp[i]);
    }
    mean_res_ramp /= static_cast<double>(gz_ramp.size());
    EXPECT_NEAR(mean_res_ramp, 0.0, 1e-9);
    EXPECT_NEAR(stats_ramp.trend_gx_mgal_per_km, 2.0, 0.2);
    EXPECT_NEAR(stats_ramp.trend_gy_mgal_per_km, -1.5, 0.2);
    EXPECT_GT(model_ramp.max_value(), 0.25);
}

TEST(FocusingInversionTest, AutoTuneHyperparametersOptimizesLayersBoundsAndGamma) {
    // Start with suboptimal user parameters: Nz = 10 (not divisible by 4), overly wide negative bound
    // [-1.2, +0.4] on a purely positive prism anomaly, and suboptimal gamma = 0.45.
    inv::InversionConfig c;
    c.nx = 12; c.ny = 12; c.nz = 10;
    c.dx = c.dy = 50.0;
    c.dz = 40.0; // Total depth extent H = 400 m
    c.depth_weight_exponent = 0.45;
    c.min_density = -1.2;
    c.max_density = 0.4;
    c.auto_tune_params = true;
    c.use_fft_solver_benchmark = false;

    int callback_eval_count = 0;
    int callback_done_count = 0;
    c.tuning_progress_callback = [&](int trial, int total, const std::string& desc, double score, double best) -> bool {
        EXPECT_GE(trial, 1);
        EXPECT_LE(trial, total);
        EXPECT_FALSE(desc.empty());
        if (score < 0.0) {
            ++callback_eval_count;
        } else {
            ++callback_done_count;
            EXPECT_LT(score, 1e200);
            EXPECT_LE(best, score);
        }
        return true;
    };

    inv::VoxelGrid<double> truth(12, 12, 8, 0, 0, 0, 50, 50, 50, 0.0);
    for (size_t ix = 4; ix < 8; ++ix)
        for (size_t iy = 4; iy < 8; ++iy)
            for (size_t iz = 1; iz < 4; ++iz)
                truth(ix, iy, iz) = 0.4;

    inv::GridGeometry g_true{12, 12, 8, 0, 0, 0, 50, 50, 50};
    std::vector<inv::Point3D<double>> obs;
    for (size_t ix = 0; ix < 12; ++ix)
        for (size_t iy = 0; iy < 12; ++iy)
            obs.emplace_back(g_true.xc(ix), g_true.yc(iy), -c.obs_height);
    inv::PfldInterfaceMeshOperator op(g_true, obs);
    std::vector<double> d_obs;
    op.apply(truth.data(), d_obs);
    for (double& v : d_obs) v += 15.0; // Include +15 mGal constant shift

    inv::InversionEngine eng(c);
    inv::VoxelGrid<double> model;
    inv::InversionStats stats;
    std::vector<double> modeled_gz;
    ASSERT_TRUE(eng.invert_columns(d_obs, model, stats, {}, {}, nullptr, &modeled_gz));

    EXPECT_TRUE(stats.auto_tuned);
    EXPECT_GT(stats.tuning_trials_evaluated, 8);
    EXPECT_EQ(model.nz(), stats.tuned_nz);
    EXPECT_NEAR(static_cast<double>(stats.tuned_nz) * stats.tuned_dz, 400.0, 1e-6);
    EXPECT_GT(stats.tuned_min_density, -1.2); // Tightened negative bound on positive anomaly
    EXPECT_GT(stats.tuned_depth_exponent, 0.5);
    EXPECT_GT(model.max_value(), 0.25);
    EXPECT_GT(callback_eval_count, 8);
    EXPECT_EQ(callback_eval_count, callback_done_count);
}

TEST(ObservationTest, HarmonicInfillSmoothlyFillsMissingHole) {
    const std::size_t nx = 8, ny = 8;
    std::vector<double> vals(nx * ny, 4.0);
    std::vector<char> valid(nx * ny, 1);
    for (std::size_t ix = 2; ix <= 4; ++ix) {
        for (std::size_t iy = 3; iy <= 5; ++iy) {
            vals[ix * ny + iy] = 0.0;
            valid[ix * ny + iy] = 0;
        }
    }
    ASSERT_TRUE(inv::observation::infill_missing_columns(nx, ny, valid, vals, 32));
    for (std::size_t ix = 0; ix < nx; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            EXPECT_NEAR(vals[ix * ny + iy], 4.0, 1e-4);
        }
    }
}

TEST(FocusingInversionTest, PriorUncertaintyModulatesReferenceFocusing) {
    inv::GridGeometry g{8, 8, 4, 0, 0, 0, 50, 50, 50};
    inv::ToeplitzGravityOperator op(g, -10.0);
    std::vector<char> active(g.cells(), 1);

    std::vector<double> truth(g.cells(), 0.0);
    for (std::size_t ix = 3; ix < 5; ++ix)
        for (std::size_t iy = 3; iy < 5; ++iy)
            for (std::size_t iz = 1; iz < 3; ++iz)
                truth[g.cell_index(ix, iy, iz)] = 0.8;

    std::vector<double> d;
    op.apply(truth, d);

    // Wrong reference anomaly offset to one side: low sigma should keep it closer to m_ref than high sigma
    std::vector<double> m_ref(g.cells(), 0.0);
    const std::size_t probe_confident = g.cell_index(1, 1, 1);
    const std::size_t probe_uncertain = g.cell_index(6, 6, 1);
    m_ref[probe_confident] = 0.35;
    m_ref[probe_uncertain] = 0.35;

    std::vector<double> sigma_const(g.cells(), 0.25);
    std::vector<double> sigma_hetero(g.cells(), 0.25);
    sigma_hetero[probe_confident] = 0.02; // confident -> stronger pull to m_ref
    sigma_hetero[probe_uncertain] = 2.00; // uncertain -> weaker pull to m_ref

    inv::SolverParams sp;
    sp.irls_iterations = 6;
    sp.cg_max_iterations = 40;
    sp.rho_start = 1.0;
    sp.sigma = 0.05;
    sp.min_density = -1.0;
    sp.max_density = 1.0;
    sp.density_scale = 0.8;

    std::vector<double> m_none = m_ref, m_const = m_ref, m_hetero = m_ref;
    inv::LevelStats st1, st2, st3;
    ASSERT_TRUE(inv::FocusingSolver::solve(g, op, d, m_none, active, &m_ref, sp, st1));
    ASSERT_TRUE(inv::FocusingSolver::solve(g, op, d, m_const, active, &m_ref, sp, st2, &sigma_const));
    ASSERT_TRUE(inv::FocusingSolver::solve(g, op, d, m_hetero, active, &m_ref, sp, st3, &sigma_hetero));

    for (std::size_t i = 0; i < g.cells(); ++i) {
        EXPECT_NEAR(m_none[i], m_const[i], 1e-9);
    }
    const double dev_conf = std::abs(m_hetero[probe_confident] - m_ref[probe_confident]);
    const double dev_uncer = std::abs(m_hetero[probe_uncertain] - m_ref[probe_uncertain]);
    EXPECT_LT(dev_conf, dev_uncer);

    // InversionSetup JSON round-trip with prior_sigma
    inv::InversionSetup s;
    s.config.nx = 2; s.config.ny = 2; s.config.nz = 2;
    s.prior = {0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0};
    s.prior_sigma = {0.05, 0.08, 0.12, 0.15, 0.02, 0.02, 0.02, 0.02};
    auto j = s.to_json();
    auto s2 = inv::InversionSetup::from_json(j);
    ASSERT_EQ(s2.prior_sigma.size(), s.prior_sigma.size());
    EXPECT_NEAR(s2.prior_sigma[2], 0.12, 1e-12);
}
