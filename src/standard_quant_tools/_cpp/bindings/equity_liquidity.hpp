#pragma once

#include "sqt/equity_liquidity.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <stdexcept>

inline void bind_equity_liquidity(pybind11::module_& m) {
    namespace py = pybind11;
    using Panel = py::array_t<double, py::array::f_style | py::array::forcecast>;
    m.def(
        "rolling_equity_liquidity",
        [](const Panel& close, const Panel& volume, long long window) {
            if (close.ndim() != 2 || volume.ndim() != 2 ||
                close.shape(0) != volume.shape(0) || close.shape(1) != volume.shape(1))
                throw std::invalid_argument(
                    "close and volume must be 2-D panels of the same shape");
            if (window < 2)
                throw std::invalid_argument("equity liquidity window must be at least 2");
            sqt::LiquidityOutputs output{};
            py::tuple results(output.size());
            for (std::size_t k = 0; k < output.size(); ++k) {
                Panel panel({close.shape(0), close.shape(1)});
                output[k] = panel.mutable_data();
                results[k] = panel;
            }
            const auto rows = static_cast<std::size_t>(close.shape(0));
            const auto columns = static_cast<std::size_t>(close.shape(1));
            const double* prices = close.data();
            const double* shares = volume.data();
            {
                py::gil_scoped_release release;
                sqt::rolling_equity_liquidity(prices, shares, rows, columns,
                                              static_cast<std::size_t>(window), output);
            }
            return results;
        },
        py::arg("close"), py::arg("volume"), py::arg("window"),
        "Trailing per-security totals on aligned daily close and share-volume panels.\n"
        "Returns notional, Amihud per million, counts of observations, returns,\n"
        "positive-notional returns, zero volumes and unchanged closes.");
}
