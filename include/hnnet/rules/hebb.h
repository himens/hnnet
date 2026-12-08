#pragma once
#include <algorithm>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
#include "hnnet/nnet.h"

namespace hnnet::rule {
    ////////////////
    // Hebb class //
    ////////////////
    class Hebb {
        public:
            // Initialize the Hebbian rule
            void init(NNet::View view, const TrainingDataType auto &data) {
                if (std::ranges::empty(data.inputs) or std::ranges::ssize(data.inputs) != std::ranges::ssize(data.targets)) {
                    throw std::invalid_argument("Hebb::init: input and target sample counts must match and be nonzero");
                }
                auto validate = [](const real_t value) {
                    if ((value != -1.0_real) and (value != 1.0_real)) {
                        throw std::invalid_argument("Hebb::init: pattern values must be -1 or +1");
                    }
                };
                _inputs.clear();
                _targets.clear();
                for (const auto &[input, target] : std::views::zip(data.inputs, data.targets)) {
                    if ((std::ranges::ssize(input) != view.input_neuron_count()) or (std::ranges::ssize(target) != view.output_neuron_count())) {
                        throw std::invalid_argument("Hebb::init: input or target size does not match the network");
                    }
                    for (const auto &value : input) {
                        validate(value);
                    }
                    for (const auto &value : target) {
                        validate(value);
                    }
                    _inputs.emplace_back(input);
                    _targets.emplace_back(target);
                }
                _view = view;
                _weights.assign(view.connection_count(), 0.0_real);
            }
            // Accumulate Hebbian weights over the pattern pairs
            bool learn() {
                // NOTE: assume connections sorted by (rx_index, tx_index) for efficient lookup
                const auto connections = _view->definition().topology.connections();
                for (const auto &[input_index, input_neuron_index] : _view->definition().neuron_indices.inputs | std::views::enumerate) {
                    for (const auto &[target_index, output_neuron_index] : _view->definition().neuron_indices.outputs | std::views::enumerate) {
                        const auto key = std::pair{output_neuron_index, input_neuron_index};
                        const auto connection = std::ranges::lower_bound(connections, key, {}, [] (const Connection &value) { return std::pair{value.rx_index, value.tx_index}; });
                        if ((connection == connections.end()) or (connection->rx_index != output_neuron_index) or (connection->tx_index != input_neuron_index)) {
                            continue;
                        }
                        const auto connection_index = std::distance(connections.begin(), connection);
                        for (const auto &[input, target] : std::views::zip(_inputs, _targets)) {
                            _weights[connection_index] += input[input_index] * target[target_index];
                        }
                    }
                }
                return true;
            }
            // Apply the learned weights
            void apply(std::vector<real_t> &weights) {
                weights = std::move(_weights);
            }
        private:
            // Data members
            std::optional<NNet::View> _view{};
            std::vector<std::span<const real_t>> _inputs{};
            std::vector<std::span<const real_t>> _targets{};
            std::vector<real_t> _weights{};
    };
}
