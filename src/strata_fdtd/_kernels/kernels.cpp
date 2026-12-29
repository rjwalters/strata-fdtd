/**
 * @file fdtd_kernels.cpp
 * @brief pybind11 bindings for FDTD acceleration kernels
 *
 * Exposes C++ FDTD kernels to Python with NumPy array support.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "fdtd_types.hpp"
#include "fdtd_step.hpp"
#include "boundaries.hpp"
#include "pml.hpp"
#include "microphones.hpp"
#include "material.hpp"
#include "em.hpp"

namespace py = pybind11;

// Helper to get raw pointer from numpy array with validation
inline float* get_float_ptr(py::array_t<float, py::array::c_style>& arr, const std::string& name) {
    auto info = arr.request();
    if (info.ndim != 3) {
        throw std::runtime_error(name + " must be 3-dimensional");
    }
    return static_cast<float*>(info.ptr);
}

inline const float* get_float_ptr_const(const py::array_t<float, py::array::c_style>& arr, const std::string& name) {
    auto info = arr.request();
    if (info.ndim != 3) {
        throw std::runtime_error(name + " must be 3-dimensional");
    }
    return static_cast<const float*>(info.ptr);
}

inline const bool* get_bool_ptr_const(const py::array_t<bool, py::array::c_style>& arr, const std::string& name) {
    auto info = arr.request();
    if (info.ndim != 3) {
        throw std::runtime_error(name + " must be 3-dimensional");
    }
    return static_cast<const bool*>(info.ptr);
}

// Extract shape from numpy array
fdtd::GridShape get_shape(const py::array& arr) {
    auto info = arr.request();
    if (info.ndim != 3) {
        throw std::runtime_error("Array must be 3-dimensional");
    }
    return fdtd::GridShape{
        static_cast<int>(info.shape[0]),
        static_cast<int>(info.shape[1]),
        static_cast<int>(info.shape[2])
    };
}

// Verify arrays have matching shapes
void check_shapes_match(const fdtd::GridShape& a, const fdtd::GridShape& b,
                        const std::string& name_a, const std::string& name_b) {
    if (a.nx != b.nx || a.ny != b.ny || a.nz != b.nz) {
        throw std::runtime_error(name_a + " and " + name_b + " must have the same shape");
    }
}

// Helper to copy numpy array to std::vector<float>
inline std::vector<float> array_to_vector(const py::array_t<float>& arr) {
    auto info = arr.request();
    const float* data = static_cast<const float*>(info.ptr);
    return std::vector<float>(data, data + info.size);
}

// Electromagnetic fields: float64, shape (3, nx, ny, nz). Bindings take them
// with noconvert(), so a wrong dtype or layout is refused and never copied.
using EMArray = py::array_t<double, py::array::c_style>;

fdtd::em::Grid em_grid(const EMArray& field) {
    if (field.ndim() != 4 || field.shape(0) != 3) {
        throw std::runtime_error("EM fields must have shape (3, nx, ny, nz)");
    }
    return fdtd::em::Grid{field.shape(1), field.shape(2), field.shape(3)};
}

void em_check_field(const EMArray& field, const fdtd::em::Grid& g, const std::string& name) {
    const auto other = em_grid(field);
    if (other.nx != g.nx || other.ny != g.ny || other.nz != g.nz) {
        throw std::runtime_error(name + " has a different grid shape");
    }
}

void em_check_cells(const EMArray& values, const fdtd::em::Grid& g, const std::string& name) {
    if (values.ndim() != 3 || values.shape(0) != g.nx || values.shape(1) != g.ny ||
        values.shape(2) != g.nz) {
        throw std::runtime_error(name + " must have shape (nx, ny, nz)");
    }
}

void bind_em(py::module_& m) {
    m.def("em_differences",
        [](const EMArray& field, EMArray& out, int axis, bool forward, double inv_dx) {
            const auto g = em_grid(field);
            em_check_field(out, g, "out");
            if (axis < 0 || axis > 2) throw std::runtime_error("axis must be 0, 1 or 2");
            fdtd::em::differences(field.data(), out.mutable_data(), g, axis, forward, inv_dx);
        },
        "Differences of a field along one axis, for the two components across it",
        py::arg("field").noconvert(), py::arg("out").noconvert(), py::arg("axis"),
        py::arg("forward"), py::arg("inv_dx"));

    m.def("em_update_h",
        [](const EMArray& E, EMArray& H, const EMArray& dt_over_mu, double inv_dx) {
            const auto g = em_grid(E);
            em_check_field(H, g, "H");
            em_check_cells(dt_over_mu, g, "dt_over_mu");
            fdtd::em::update_h(E.data(), H.mutable_data(), dt_over_mu.data(), g, inv_dx);
        },
        "H -= dt_over_mu * curl E",
        py::arg("E").noconvert(), py::arg("H").noconvert(),
        py::arg("dt_over_mu").noconvert(), py::arg("inv_dx"));

    m.def("em_update_d",
        [](const EMArray& H, EMArray& D, double dt, double inv_dx) {
            const auto g = em_grid(H);
            em_check_field(D, g, "D");
            fdtd::em::update_d(H.data(), D.mutable_data(), g, dt, inv_dx);
        },
        "D += dt * curl H inside the conducting faces",
        py::arg("H").noconvert(), py::arg("D").noconvert(), py::arg("dt"), py::arg("inv_dx"));

    m.def("em_curl_h",
        [](const EMArray& dx, const EMArray& dy, const EMArray& dz, EMArray& H,
           const EMArray& dt_over_mu) {
            const auto g = em_grid(H);
            em_check_field(dx, g, "dx");
            em_check_field(dy, g, "dy");
            em_check_field(dz, g, "dz");
            em_check_cells(dt_over_mu, g, "dt_over_mu");
            fdtd::em::curl_h(dx.data(), dy.data(), dz.data(), H.mutable_data(),
                             dt_over_mu.data(), g);
        },
        "em_update_h from difference arrays of E",
        py::arg("dx").noconvert(), py::arg("dy").noconvert(), py::arg("dz").noconvert(),
        py::arg("H").noconvert(), py::arg("dt_over_mu").noconvert());

    m.def("em_curl_d",
        [](const EMArray& dx, const EMArray& dy, const EMArray& dz, EMArray& D, double dt) {
            const auto g = em_grid(D);
            em_check_field(dx, g, "dx");
            em_check_field(dy, g, "dy");
            em_check_field(dz, g, "dz");
            fdtd::em::curl_d(dx.data(), dy.data(), dz.data(), D.mutable_data(), g, dt);
        },
        "em_update_d from difference arrays of H",
        py::arg("dx").noconvert(), py::arg("dy").noconvert(), py::arg("dz").noconvert(),
        py::arg("D").noconvert(), py::arg("dt"));

    m.def("em_update_e",
        [](const EMArray& D, EMArray& E, const EMArray& inv_eps) {
            const auto g = em_grid(D);
            em_check_field(E, g, "E");
            em_check_cells(inv_eps, g, "inv_eps");
            fdtd::em::update_e(D.data(), E.mutable_data(), inv_eps.data(), g);
        },
        "E = D * inv_eps",
        py::arg("D").noconvert(), py::arg("E").noconvert(), py::arg("inv_eps").noconvert());
}

PYBIND11_MODULE(_kernels, m) {
    m.doc() = "FDTD acoustic simulation kernels (C++ accelerated)";

    // Version and build info
    m.attr("__version__") = FDTD_KERNELS_VERSION;
#if FDTD_HAS_OPENMP
    m.attr("has_openmp") = true;
#else
    m.attr("has_openmp") = false;
#endif

    // Get number of OpenMP threads
    m.def("get_num_threads", []() -> int {
#if FDTD_HAS_OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    }, "Get the number of OpenMP threads available");

    m.def("set_num_threads", [](int n) {
#if FDTD_HAS_OPENMP
        omp_set_num_threads(n);
#else
        if (n != 1) {
            throw std::runtime_error("OpenMP not available, cannot set thread count");
        }
#endif
    }, "Set the number of OpenMP threads", py::arg("n"));

    // ==========================================================================
    // Core FDTD step functions
    // ==========================================================================

    m.def("update_velocity",
        [](const py::array_t<float, py::array::c_style>& p,
           py::array_t<float, py::array::c_style>& vx,
           py::array_t<float, py::array::c_style>& vy,
           py::array_t<float, py::array::c_style>& vz,
           float coeff_v) {

            auto shape = get_shape(p);
            check_shapes_match(shape, get_shape(vx), "p", "vx");
            check_shapes_match(shape, get_shape(vy), "p", "vy");
            check_shapes_match(shape, get_shape(vz), "p", "vz");

            const float* p_ptr = get_float_ptr_const(p, "p");
            float* vx_ptr = get_float_ptr(vx, "vx");
            float* vy_ptr = get_float_ptr(vy, "vy");
            float* vz_ptr = get_float_ptr(vz, "vz");

            fdtd::update_velocity(p_ptr, vx_ptr, vy_ptr, vz_ptr, shape, coeff_v);
        },
        R"doc(
        Update velocity fields from pressure gradient.

        Args:
            p: Pressure field (nx, ny, nz) float32, read-only
            vx: X-velocity field (nx, ny, nz) float32, modified in place
            vy: Y-velocity field (nx, ny, nz) float32, modified in place
            vz: Z-velocity field (nx, ny, nz) float32, modified in place
            coeff_v: Velocity update coefficient
        )doc",
        py::arg("p"), py::arg("vx"), py::arg("vy"), py::arg("vz"),
        py::arg("coeff_v")
    );

    m.def("update_pressure",
        [](py::array_t<float, py::array::c_style>& p,
           const py::array_t<float, py::array::c_style>& vx,
           const py::array_t<float, py::array::c_style>& vy,
           const py::array_t<float, py::array::c_style>& vz,
           const py::array_t<bool, py::array::c_style>& geometry,
           float coeff_p) {

            auto shape = get_shape(p);
            check_shapes_match(shape, get_shape(vx), "p", "vx");
            check_shapes_match(shape, get_shape(vy), "p", "vy");
            check_shapes_match(shape, get_shape(vz), "p", "vz");
            check_shapes_match(shape, get_shape(geometry), "p", "geometry");

            float* p_ptr = get_float_ptr(p, "p");
            const float* vx_ptr = get_float_ptr_const(vx, "vx");
            const float* vy_ptr = get_float_ptr_const(vy, "vy");
            const float* vz_ptr = get_float_ptr_const(vz, "vz");
            const bool* geo_ptr = get_bool_ptr_const(geometry, "geometry");

            fdtd::update_pressure(p_ptr, vx_ptr, vy_ptr, vz_ptr, geo_ptr, shape, coeff_p);
        },
        R"doc(
        Update pressure field from velocity divergence.

        Args:
            p: Pressure field (nx, ny, nz) float32, modified in place
            vx: X-velocity field (nx, ny, nz) float32, read-only
            vy: Y-velocity field (nx, ny, nz) float32, read-only
            vz: Z-velocity field (nx, ny, nz) float32, read-only
            geometry: Boolean mask (nx, ny, nz), True=air, False=solid
            coeff_p: Pressure update coefficient
        )doc",
        py::arg("p"), py::arg("vx"), py::arg("vy"), py::arg("vz"),
        py::arg("geometry"), py::arg("coeff_p")
    );

    m.def("fdtd_step",
        [](py::array_t<float, py::array::c_style>& p,
           py::array_t<float, py::array::c_style>& vx,
           py::array_t<float, py::array::c_style>& vy,
           py::array_t<float, py::array::c_style>& vz,
           const py::array_t<bool, py::array::c_style>& geometry,
           float coeff_v, float coeff_p) {

            auto shape = get_shape(p);
            check_shapes_match(shape, get_shape(vx), "p", "vx");
            check_shapes_match(shape, get_shape(vy), "p", "vy");
            check_shapes_match(shape, get_shape(vz), "p", "vz");
            check_shapes_match(shape, get_shape(geometry), "p", "geometry");

            float* p_ptr = get_float_ptr(p, "p");
            float* vx_ptr = get_float_ptr(vx, "vx");
            float* vy_ptr = get_float_ptr(vy, "vy");
            float* vz_ptr = get_float_ptr(vz, "vz");
            const bool* geo_ptr = get_bool_ptr_const(geometry, "geometry");

            fdtd::FDTDCoeffs coeffs{coeff_v, coeff_p};
            fdtd::fdtd_step(p_ptr, vx_ptr, vy_ptr, vz_ptr, geo_ptr, shape, coeffs);
        },
        R"doc(
        Perform one FDTD timestep (velocity + pressure update).

        NOTE: This fused function does NOT apply rigid boundaries between
        velocity and pressure updates. For proper energy conservation with
        rigid boundaries, use update_velocity() + apply_rigid_boundaries() +
        update_pressure() separately.

        Args:
            p: Pressure field (nx, ny, nz) float32, modified in place
            vx: X-velocity field (nx, ny, nz) float32, modified in place
            vy: Y-velocity field (nx, ny, nz) float32, modified in place
            vz: Z-velocity field (nx, ny, nz) float32, modified in place
            geometry: Boolean mask (nx, ny, nz), True=air, False=solid
            coeff_v: Velocity update coefficient
            coeff_p: Pressure update coefficient
        )doc",
        py::arg("p"), py::arg("vx"), py::arg("vy"), py::arg("vz"),
        py::arg("geometry"), py::arg("coeff_v"), py::arg("coeff_p")
    );

    // ==========================================================================
    // Boundary conditions
    // ==========================================================================

    py::class_<fdtd::BoundaryCells>(m, "BoundaryCells",
        "Pre-computed boundary cell indices for rigid boundaries")
        .def(py::init<>())
        .def_readonly("vx_indices", &fdtd::BoundaryCells::vx_indices)
        .def_readonly("vy_indices", &fdtd::BoundaryCells::vy_indices)
        .def_readonly("vz_indices", &fdtd::BoundaryCells::vz_indices)
        .def("empty", &fdtd::BoundaryCells::empty)
        .def("total_size", &fdtd::BoundaryCells::total_size);

    m.def("precompute_boundary_cells",
        [](const py::array_t<bool, py::array::c_style>& geometry) {
            auto shape = get_shape(geometry);
            const bool* geo_ptr = get_bool_ptr_const(geometry, "geometry");
            return fdtd::precompute_boundary_cells(geo_ptr, shape);
        },
        R"doc(
        Pre-compute boundary cell indices from geometry mask.

        Args:
            geometry: Boolean mask (nx, ny, nz), True=air, False=solid

        Returns:
            BoundaryCells object with pre-computed indices
        )doc",
        py::arg("geometry")
    );

    m.def("apply_rigid_boundaries",
        [](py::array_t<float, py::array::c_style>& vx,
           py::array_t<float, py::array::c_style>& vy,
           py::array_t<float, py::array::c_style>& vz,
           const fdtd::BoundaryCells& bc) {
            float* vx_ptr = get_float_ptr(vx, "vx");
            float* vy_ptr = get_float_ptr(vy, "vy");
            float* vz_ptr = get_float_ptr(vz, "vz");
            fdtd::apply_rigid_boundaries(vx_ptr, vy_ptr, vz_ptr, bc);
        },
        R"doc(
        Apply rigid boundary conditions using pre-computed indices.

        Args:
            vx: X-velocity field, modified in place
            vy: Y-velocity field, modified in place
            vz: Z-velocity field, modified in place
            bc: Pre-computed BoundaryCells from precompute_boundary_cells()
        )doc",
        py::arg("vx"), py::arg("vy"), py::arg("vz"), py::arg("bc")
    );

    // ==========================================================================
    // PML boundaries
    // ==========================================================================

    m.def("cpml_update",
        [](py::array_t<float, py::array::c_style>& target,
           const py::array_t<float, py::array::c_style>& source,
           const py::object& geometry_obj,
           py::array_t<float, py::array::c_style>& psi,
           const py::array_t<float, py::array::c_style | py::array::forcecast>& b,
           const py::array_t<float, py::array::c_style | py::array::forcecast>& a,
           const py::array_t<float, py::array::c_style | py::array::forcecast>& coeff,
           int axis, bool forward) {
            auto shape = get_shape(target);
            const int n[3] = {shape.nx, shape.ny, shape.nz};
            if (axis < 0 || axis > 2) throw std::runtime_error("axis must be 0, 1 or 2");
            const int depth = static_cast<int>(b.size() / 2);
            const long cells = static_cast<long>(n[0]) * n[1] * n[2];
            if (depth < 1 || depth >= n[axis] || a.size() != b.size() || coeff.size() != b.size()
                || source.size() != cells || psi.size() != cells / n[axis] * 2 * depth) {
                throw std::runtime_error("cpml_update: array sizes do not match");
            }
            py::array_t<bool, py::array::c_style> geometry;
            const bool* geometry_ptr = nullptr;
            if (!geometry_obj.is_none()) {
                geometry = geometry_obj.cast<py::array_t<bool, py::array::c_style>>();
                if (geometry.size() != cells) throw std::runtime_error("cpml_update: geometry size");
                geometry_ptr = geometry.data();
            }
            fdtd::cpml_update(
                get_float_ptr(target, "target"), source.data(), geometry_ptr,
                psi.mutable_data(), b.data(), a.data(), coeff.data(), shape, axis, depth, forward);
        },
        "Update the CPML memory variable of one axis (both sides) and add it to a field",
        py::arg("target").noconvert(), py::arg("source"), py::arg("geometry"),
        py::arg("psi").noconvert(), py::arg("b"), py::arg("a"), py::arg("coeff"),
        py::arg("axis"), py::arg("forward")
    );

    // ==========================================================================
    // Microphone recording (Issue #102)
    // ==========================================================================

    py::class_<fdtd::MicrophoneData>(m, "MicrophoneData",
        "Pre-computed interpolation data for batch microphone recording")
        .def(py::init<>())
        .def_readonly("n_mics", &fdtd::MicrophoneData::n_mics)
        .def("empty", &fdtd::MicrophoneData::empty)
        .def("total_indices", &fdtd::MicrophoneData::total_indices);

    m.def("precompute_microphone_data",
        [](const py::array_t<float, py::array::c_style>& grid_positions,
           int nx, int ny, int nz) {
            auto info = grid_positions.request();
            if (info.ndim != 1 || info.shape[0] % 3 != 0) {
                throw std::runtime_error(
                    "grid_positions must be 1D array with length divisible by 3"
                );
            }
            int n_mics = static_cast<int>(info.shape[0]) / 3;
            const float* pos_ptr = static_cast<const float*>(info.ptr);
            fdtd::GridShape shape{nx, ny, nz};
            return fdtd::precompute_microphone_data(pos_ptr, n_mics, shape);
        },
        R"doc(
        Pre-compute microphone interpolation data from grid positions.

        Args:
            grid_positions: Flattened grid coordinates [n_mics * 3] as
                           (gx, gy, gz) triples in grid units (not meters)
            nx, ny, nz: Grid dimensions

        Returns:
            MicrophoneData object with pre-computed indices and weights
        )doc",
        py::arg("grid_positions"), py::arg("nx"), py::arg("ny"), py::arg("nz")
    );

    m.def("record_microphones_batch",
        [](const py::array_t<float, py::array::c_style>& pressure,
           const fdtd::MicrophoneData& mic_data,
           py::array_t<float, py::array::c_style>& output) {
            auto shape = get_shape(pressure);
            const float* p_ptr = get_float_ptr_const(pressure, "pressure");

            auto out_info = output.request();
            if (out_info.ndim != 1 || out_info.shape[0] < mic_data.n_mics) {
                throw std::runtime_error(
                    "output must be 1D array with length >= n_mics"
                );
            }
            float* out_ptr = static_cast<float*>(out_info.ptr);

            fdtd::record_microphones_batch(p_ptr, mic_data, shape, out_ptr);
        },
        R"doc(
        Record pressure at all microphones using batch trilinear interpolation.

        Args:
            pressure: 3D pressure field (nx, ny, nz) float32, read-only
            mic_data: Pre-computed MicrophoneData from precompute_microphone_data()
            output: Output buffer (n_mics,) float32, modified in place

        Note:
            Uses OpenMP parallelization for microphone counts >= 16.
        )doc",
        py::arg("pressure"), py::arg("mic_data"), py::arg("output")
    );

    // ==========================================================================
    // Nonuniform grid support (Issue #131)
    // ==========================================================================

    py::class_<fdtd::NonuniformGridData>(m, "NonuniformGridData",
        "Pre-computed spacing arrays for nonuniform FDTD grids")
        .def(py::init<>())
        .def_readonly("inv_dx_face", &fdtd::NonuniformGridData::inv_dx_face)
        .def_readonly("inv_dy_face", &fdtd::NonuniformGridData::inv_dy_face)
        .def_readonly("inv_dz_face", &fdtd::NonuniformGridData::inv_dz_face)
        .def_readonly("inv_dx_cell", &fdtd::NonuniformGridData::inv_dx_cell)
        .def_readonly("inv_dy_cell", &fdtd::NonuniformGridData::inv_dy_cell)
        .def_readonly("inv_dz_cell", &fdtd::NonuniformGridData::inv_dz_cell)
        .def("is_valid", &fdtd::NonuniformGridData::is_valid,
             "Check if data is valid for a given grid shape");

    m.def("create_nonuniform_grid_data",
        [](const py::array_t<float>& inv_dx_face,
           const py::array_t<float>& inv_dy_face,
           const py::array_t<float>& inv_dz_face,
           const py::array_t<float>& inv_dx_cell,
           const py::array_t<float>& inv_dy_cell,
           const py::array_t<float>& inv_dz_cell) {
            fdtd::NonuniformGridData data;
            data.inv_dx_face = array_to_vector(inv_dx_face);
            data.inv_dy_face = array_to_vector(inv_dy_face);
            data.inv_dz_face = array_to_vector(inv_dz_face);
            data.inv_dx_cell = array_to_vector(inv_dx_cell);
            data.inv_dy_cell = array_to_vector(inv_dy_cell);
            data.inv_dz_cell = array_to_vector(inv_dz_cell);
            return data;
        },
        R"doc(
        Create NonuniformGridData from spacing arrays.

        Args:
            inv_dx_face: 1/dx for velocity x-updates (nx-1 elements)
            inv_dy_face: 1/dy for velocity y-updates (ny-1 elements)
            inv_dz_face: 1/dz for velocity z-updates (nz-1 elements)
            inv_dx_cell: 1/dx for pressure updates (nx elements)
            inv_dy_cell: 1/dy for pressure updates (ny elements)
            inv_dz_cell: 1/dz for pressure updates (nz elements)

        Returns:
            NonuniformGridData object with copied spacing arrays
        )doc",
        py::arg("inv_dx_face"), py::arg("inv_dy_face"), py::arg("inv_dz_face"),
        py::arg("inv_dx_cell"), py::arg("inv_dy_cell"), py::arg("inv_dz_cell")
    );

    m.def("update_velocity_nonuniform",
        [](const py::array_t<float, py::array::c_style>& p,
           py::array_t<float, py::array::c_style>& vx,
           py::array_t<float, py::array::c_style>& vy,
           py::array_t<float, py::array::c_style>& vz,
           const fdtd::NonuniformGridData& grid_data,
           float coeff_v_base) {

            auto shape = get_shape(p);
            check_shapes_match(shape, get_shape(vx), "p", "vx");
            check_shapes_match(shape, get_shape(vy), "p", "vy");
            check_shapes_match(shape, get_shape(vz), "p", "vz");

            if (!grid_data.is_valid(shape)) {
                throw std::runtime_error(
                    "NonuniformGridData is not valid for the given array shape"
                );
            }

            const float* p_ptr = get_float_ptr_const(p, "p");
            float* vx_ptr = get_float_ptr(vx, "vx");
            float* vy_ptr = get_float_ptr(vy, "vy");
            float* vz_ptr = get_float_ptr(vz, "vz");

            fdtd::update_velocity_nonuniform(
                p_ptr, vx_ptr, vy_ptr, vz_ptr, shape, grid_data, coeff_v_base
            );
        },
        R"doc(
        Update velocity fields for nonuniform grids.

        Args:
            p: Pressure field (nx, ny, nz) float32, read-only
            vx: X-velocity field (nx, ny, nz) float32, modified in place
            vy: Y-velocity field (nx, ny, nz) float32, modified in place
            vz: Z-velocity field (nx, ny, nz) float32, modified in place
            grid_data: Pre-computed NonuniformGridData
            coeff_v_base: Base velocity coefficient (-dt / rho)
        )doc",
        py::arg("p"), py::arg("vx"), py::arg("vy"), py::arg("vz"),
        py::arg("grid_data"), py::arg("coeff_v_base")
    );

    m.def("update_pressure_nonuniform",
        [](py::array_t<float, py::array::c_style>& p,
           const py::array_t<float, py::array::c_style>& vx,
           const py::array_t<float, py::array::c_style>& vy,
           const py::array_t<float, py::array::c_style>& vz,
           const py::array_t<bool, py::array::c_style>& geometry,
           const fdtd::NonuniformGridData& grid_data,
           float coeff_p_base) {

            auto shape = get_shape(p);
            check_shapes_match(shape, get_shape(vx), "p", "vx");
            check_shapes_match(shape, get_shape(vy), "p", "vy");
            check_shapes_match(shape, get_shape(vz), "p", "vz");
            check_shapes_match(shape, get_shape(geometry), "p", "geometry");

            if (!grid_data.is_valid(shape)) {
                throw std::runtime_error(
                    "NonuniformGridData is not valid for the given array shape"
                );
            }

            float* p_ptr = get_float_ptr(p, "p");
            const float* vx_ptr = get_float_ptr_const(vx, "vx");
            const float* vy_ptr = get_float_ptr_const(vy, "vy");
            const float* vz_ptr = get_float_ptr_const(vz, "vz");
            const bool* geo_ptr = get_bool_ptr_const(geometry, "geometry");

            fdtd::update_pressure_nonuniform(
                p_ptr, vx_ptr, vy_ptr, vz_ptr, geo_ptr, shape, grid_data, coeff_p_base
            );
        },
        R"doc(
        Update pressure field for nonuniform grids.

        Args:
            p: Pressure field (nx, ny, nz) float32, modified in place
            vx: X-velocity field (nx, ny, nz) float32, read-only
            vy: Y-velocity field (nx, ny, nz) float32, read-only
            vz: Z-velocity field (nx, ny, nz) float32, read-only
            geometry: Boolean mask (nx, ny, nz), True=air, False=solid
            grid_data: Pre-computed NonuniformGridData
            coeff_p_base: Base pressure coefficient (-rho * c^2 * dt)
        )doc",
        py::arg("p"), py::arg("vx"), py::arg("vy"), py::arg("vz"),
        py::arg("geometry"), py::arg("grid_data"), py::arg("coeff_p_base")
    );

    m.def("fdtd_step_nonuniform",
        [](py::array_t<float, py::array::c_style>& p,
           py::array_t<float, py::array::c_style>& vx,
           py::array_t<float, py::array::c_style>& vy,
           py::array_t<float, py::array::c_style>& vz,
           const py::array_t<bool, py::array::c_style>& geometry,
           const fdtd::NonuniformGridData& grid_data,
           float coeff_v_base, float coeff_p_base) {

            auto shape = get_shape(p);
            check_shapes_match(shape, get_shape(vx), "p", "vx");
            check_shapes_match(shape, get_shape(vy), "p", "vy");
            check_shapes_match(shape, get_shape(vz), "p", "vz");
            check_shapes_match(shape, get_shape(geometry), "p", "geometry");

            if (!grid_data.is_valid(shape)) {
                throw std::runtime_error(
                    "NonuniformGridData is not valid for the given array shape"
                );
            }

            float* p_ptr = get_float_ptr(p, "p");
            float* vx_ptr = get_float_ptr(vx, "vx");
            float* vy_ptr = get_float_ptr(vy, "vy");
            float* vz_ptr = get_float_ptr(vz, "vz");
            const bool* geo_ptr = get_bool_ptr_const(geometry, "geometry");

            fdtd::FDTDCoeffsBase coeffs{coeff_v_base, coeff_p_base};
            fdtd::fdtd_step_nonuniform(
                p_ptr, vx_ptr, vy_ptr, vz_ptr, geo_ptr, shape, grid_data, coeffs
            );
        },
        R"doc(
        Perform one FDTD timestep for nonuniform grids.

        NOTE: This fused function does NOT apply rigid boundaries between
        velocity and pressure updates. For proper energy conservation with
        rigid boundaries, use update_velocity_nonuniform() +
        apply_rigid_boundaries() + update_pressure_nonuniform() separately.

        Args:
            p: Pressure field (nx, ny, nz) float32, modified in place
            vx: X-velocity field (nx, ny, nz) float32, modified in place
            vy: Y-velocity field (nx, ny, nz) float32, modified in place
            vz: Z-velocity field (nx, ny, nz) float32, modified in place
            geometry: Boolean mask (nx, ny, nz), True=air, False=solid
            grid_data: Pre-computed NonuniformGridData
            coeff_v_base: Base velocity coefficient (-dt / rho)
            coeff_p_base: Base pressure coefficient (-rho * c^2 * dt)
        )doc",
        py::arg("p"), py::arg("vx"), py::arg("vy"), py::arg("vz"),
        py::arg("geometry"), py::arg("grid_data"),
        py::arg("coeff_v_base"), py::arg("coeff_p_base")
    );

    // ==========================================================================
    // Materials with their own density and bulk modulus
    // ==========================================================================

    m.def("material_gather",
        [](const py::array_t<float, py::array::c_style>& field,
           const py::array_t<int64_t, py::array::c_style>& index,
           py::array_t<float, py::array::c_style>& out) {
            if (index.size() != out.size()) throw std::runtime_error("material_gather: sizes differ");
            fdtd::material_gather(field.data(), index.data(), out.mutable_data(), index.size());
        },
        "Copy the listed values of a field",
        py::arg("field").noconvert(), py::arg("index").noconvert(), py::arg("out").noconvert()
    );

    m.def("material_advance",
        [](py::array_t<float, py::array::c_style>& field,
           const py::array_t<int64_t, py::array::c_style>& index,
           const py::array_t<float, py::array::c_style>& old,
           py::array_t<float, py::array::c_style>& state,
           const py::array_t<float, py::array::c_style>& M,
           const py::array_t<float, py::array::c_style>& N,
           const py::array_t<float, py::array::c_style>& C,
           float gain, float drag, bool is_face) {
            const auto systems = M.size() / 4;
            if (old.size() != index.size() || state.size() != systems * 2 * index.size()
                || M.size() != systems * 4 || N.size() != systems * 2 || C.size() != systems * 2) {
                throw std::runtime_error("material_advance: array sizes do not match");
            }
            fdtd::material_advance(
                field.mutable_data(), index.data(), old.data(), state.mutable_data(),
                M.data(), N.data(), C.data(), gain, drag, is_face,
                static_cast<int>(systems), index.size());
        },
        "Replace the air update of one material's faces or cells by its own",
        py::arg("field").noconvert(), py::arg("index").noconvert(), py::arg("old").noconvert(),
        py::arg("state").noconvert(), py::arg("M"), py::arg("N"), py::arg("C"),
        py::arg("gain"), py::arg("drag"), py::arg("is_face")
    );

    // ==========================================================================
    // Electromagnetic Yee scheme
    // ==========================================================================

    bind_em(m);
}
