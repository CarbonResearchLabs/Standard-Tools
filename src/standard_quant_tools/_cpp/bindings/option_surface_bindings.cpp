#include "sqt/fp_contract.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <stdexcept>

#include "sqt/option_surface.hpp"

namespace py = pybind11;

void bind_option_surface(py::module_& m) {
    using Values = py::array_t<double, py::array::c_style | py::array::forcecast>;
    using Offsets = py::array_t<std::int64_t, py::array::c_style>;
    m.def("option_surface_grid", [](
              const Values& log_strikes, const Values& variance, const Offsets& offsets,
              const Values& days, const Values& targets, const Values& x) {
        if (log_strikes.ndim() != 1 || variance.ndim() != 1 || offsets.ndim() != 1 ||
            days.ndim() != 1 || targets.ndim() != 1 || x.ndim() != 1)
            throw std::invalid_argument("option_surface_grid: all arrays must be 1-D");
        const auto n = days.size(), t = targets.size(), w = x.size();
        if (n < 1 || t < 1 || w < 1 || n > log_strikes.size() ||
            offsets.size() != n + 1 || log_strikes.size() != variance.size())
            throw std::invalid_argument("option_surface_grid: incompatible or empty inputs");
        // Bound allocations even for direct callers of the compiled helper.
        constexpr py::ssize_t max_cells = 8000000;
        if (n > max_cells / 4 || n > max_cells / w || t > max_cells / w)
            throw std::invalid_argument("option_surface_grid: output grid is too large");
        py::array_t<double> observed({n, w}), requested({t, w});
        py::array_t<double> calendar({n - 1, py::ssize_t{4}});
        {
            py::gil_scoped_release release;
            sqt::option_surface_grid(
                log_strikes.data(), variance.data(), log_strikes.size(),
                offsets.data(), days.data(), n, targets.data(), t, x.data(), w,
                observed.mutable_data(), requested.mutable_data(), calendar.mutable_data());
        }
        return py::make_tuple(observed, requested, calendar);
    }, py::arg("log_strikes"), py::arg("variance"), py::arg("offsets").noconvert(),
       py::arg("days"), py::arg("targets"), py::arg("x"),
       "Interpolate total variance inside observed strikes and expiries, and compare adjacent slices.");
}
