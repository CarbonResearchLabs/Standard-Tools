#include "sqt/fp_contract.hpp"
#include "sqt/option_paths.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>

namespace py = pybind11;

void bind_option_paths(py::module_& m) {
    using Values = py::array_t<double, py::array::c_style | py::array::forcecast>;
    m.def("option_path_pairs", [](const Values& shocks, const Values& drift,
                                  const Values& scale, bool averages) {
        if (shocks.ndim() != 2 || drift.ndim() != 1 || scale.ndim() != 1 ||
            shocks.shape(1) != drift.size() || drift.size() != scale.size())
            throw std::invalid_argument("option_path_pairs: expected (pairs, steps) and two step vectors");
        const auto n = shocks.shape(0), steps = shocks.shape(1);
        if (n < 1 || n > 1000000 || steps < 1 || steps > 4096 || n > 16000000 / steps)
            throw std::invalid_argument("option_path_pairs: unsupported dimensions");
        py::array_t<double> result({n, py::ssize_t{2}, py::ssize_t{3}});
        {
            py::gil_scoped_release release;
            sqt::option_path_pairs(shocks.data(), drift.data(), scale.data(), n, steps,
                                   averages, result.mutable_data());
        }
        return result;
    }, py::arg("shocks"), py::arg("drift"), py::arg("scale"), py::arg("averages"),
       "Reduce antithetic lognormal paths to terminal, mean or extremum statistics.");
}
