#pragma once
#include <algorithm>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "hnnet/activation.h"
#include "hnnet/topology.h"
#include "hnnet/learning_rule_type.h"
#include "hnnet/update_backend_type.h"
#include "utils/timer.h"

namespace hnnet {
    ////////////////
    // NNet class //
    ////////////////
    class NNet {
        public:
            // Data types
            struct NeuronIndices {
                std::vector<index_t> inputs;
                std::vector<index_t> outputs;
                std::vector<index_t> biases;
            };
            struct NetDefinition {
                Topology topology;
                std::vector<Activation> activations;
                NeuronIndices neuron_indices;
            };
            struct Partition {
                index_t rx_index;
                index_t connection_begin;
                index_t connection_end;
            };
            class View {
                public:
                    int_t neuron_count() const {
                        return _net->_definition.topology.neuron_count;
                    }
                    int_t input_neuron_count() const {
                        return std::ssize(_net->_definition.neuron_indices.inputs);
                    }
                    int_t output_neuron_count() const {
                        return std::ssize(_net->_definition.neuron_indices.outputs);
                    }
                    int_t connection_count() const {
                        return std::ssize(_net->_definition.topology.connections);
                    }
                    const NetDefinition& definition() const {
                        return _net->_definition;
                    }
                    std::span<const real_t> weights() const {
                        return _net->_weights;
                    }
                    std::span<const Partition> partitions() const {
                        return _net->_partitions;
                    }
                protected:
                    explicit View(NNet& net) : _net(&net) {}
                private:
                    friend class NNet;
                    NNet* _net{nullptr};
            };
            class State {
                public:
                    explicit State(const int_t neuron_count) {
                        if (neuron_count < 0) {
                            throw std::invalid_argument("NNet::State: invalid neuron count!");
                        }
                        _signals.resize(neuron_count, 0.0_real);
                        _weighted_sums.resize(neuron_count, 0.0_real);
                    }
                    std::span<const real_t> signals() const {
                        return _signals;
                    }
                    std::span<real_t> signals() {
                        return _signals;
                    }
                    std::span<const real_t> weighted_sums() const {
                        return _weighted_sums;
                    }
                    std::span<real_t> weighted_sums() {
                        return _weighted_sums;
                    }
                    void seed(const View &view, const DataType auto &input) {
                        const auto &definition = view.definition();
                        const auto &activations = definition.activations;
                        if ((std::ranges::ssize(input) != view.input_neuron_count()) or
                            (_signals.size() != activations.size()) or
                            (_weighted_sums.size() != activations.size())) {
                            throw std::invalid_argument("NNet::State::seed: size error!");
                        }
                        for (const auto &[input_neuron_index, input_value] : std::views::zip(definition.neuron_indices.inputs, input)) {
                            _weighted_sums[input_neuron_index] = input_value;
                            _signals[input_neuron_index] = activations[input_neuron_index](input_value);
                        }
                        for (const auto &bias_neuron_index : definition.neuron_indices.biases) {
                            _weighted_sums[bias_neuron_index] = 1.0_real;
                            _signals[bias_neuron_index] = activations[bias_neuron_index](1.0_real);
                        }
                    }
                private:
                    std::vector<real_t> _signals{};
                    std::vector<real_t> _weighted_sums{};
            };
        public:
            // Constructor
            NNet(NetDefinition definition) : _definition(std::move(definition)), _weights(_definition.topology.connections.size(), 0.0_real) {
                const auto neuron_count = _definition.topology.neuron_count;
                if ((neuron_count < 0) or (std::ssize(_definition.activations) != neuron_count)) {
                    throw std::invalid_argument("NNet::NNet: activation count must match neuron count!");
                }
                for (const auto &[tx_index, rx_index] : _definition.topology.connections) {
                    if ((tx_index < 0) or (tx_index >= neuron_count) or (rx_index < 0) or (rx_index >= neuron_count)) {
                        throw std::out_of_range("NNet::NNet: connection index out-of-range!");
                    }
                }
                if (has_duplicate_connection(_definition.topology.connections)) {
                    throw std::invalid_argument("NNet::NNet: duplicate connection!");
                }
                for (const auto list : {std::span<const index_t>{_definition.neuron_indices.inputs},
                                        std::span<const index_t>{_definition.neuron_indices.outputs},
                                        std::span<const index_t>{_definition.neuron_indices.biases}}) {
                    for (const auto index : list) {
                        if ((index < 0) or (index >= neuron_count)) {
                            throw std::out_of_range("NNet::NNet: neuron index out-of-range!");
                        }
                    }
                    if (has_duplicate_index(list)) {
                        throw std::invalid_argument("NNet::NNet: duplicate neuron index!");
                    }
                }
                for (const auto bias : _definition.neuron_indices.biases) {
                    if ((std::ranges::find(_definition.neuron_indices.inputs, bias) != _definition.neuron_indices.inputs.end()) or
                        (std::ranges::find(_definition.neuron_indices.outputs, bias) != _definition.neuron_indices.outputs.end())) {
                        throw std::invalid_argument("NNet::NNet: bias cannot be input or output!");
                    }
                }
                _partitions = make_partitions(_definition.topology.connections);
                std::println("NNet::NNet: neuron(s): {}, connection(s): {}, partition(s): {}", neuron_count, _definition.topology.connections.size(), _partitions.size());
            }
            // Destructor
            virtual ~NNet() = default;
            // Create a view of the net
            View view() {
                return View(*this);
            }
            // Train net using a set of training samples
            template <typename Self, TrainingDataType Data, LearningRuleType<typename Self::View, Data> LearningRule>
                void train(this Self &self, const Data &data, LearningRule rule) {
                    if (self._trained) {
                        std::println("NNet::train: net is already trained!");
                        return;
                    }
                    constexpr int_t max_epochs{1'000'000};
                    int_t epoch{0};
                    utils::Timer timer{};
                    auto view = self.view();
                    std::println("NNet::train: ==================================");
                    std::println("NNet::train: Training net with {} samples...   ", std::ranges::ssize(data.inputs));
                    std::println("NNet::train: ==================================");
                    timer.start();
                    rule.init(view, data);
                    while (not self._trained and (epoch <= max_epochs)) {
                        self._trained = rule.learn();
                        epoch++;
                        std::println("NNet::train: epoch: {}, elapsed time: {:.5f}s", epoch, timer.get_elapsed_time_s());
                    }
                    rule.apply(self._weights);
                    if (self._trained) {
                        std::println("NNet::train: Training summary:");
                        std::println("NNet::train: elapsed time: {:.5f}s", timer.get_elapsed_time_s());
                        std::println("NNet::train: epochs: {}", epoch);
                    }
                    else {
                        std::println("NNet::train: net training failed!");
                    }
                }
            // Infer from data
            template <typename Self, DatasetType Inputs, net::update::BackendType<Inputs, dataset_vector_t, typename Self::View> Backend>
                dataset_vector_t infer(this Self &self, const Inputs &inputs, Backend backend) {
                    if (not self._trained) {
                        std::println("NNet::infer: try to infer from an untrained net!");
                        return {};
                    }
                    auto view = self.view();
                    dataset_vector_t outputs;
                    backend.init(view);
                    backend.to_device(inputs);
                    backend.update_states(view.weights());
                    backend.to_host(outputs);
                    return outputs;
                }
        protected: 
            // Data types
            using IndexPair = std::pair<index_t, index_t>;
            struct IndexPairHash {
                int_t operator()(const IndexPair &pair) const {
                    return std::hash<index_t>{}(pair.first) ^ (std::hash<index_t>{}(pair.second) << 1);
                }
            };
            // Getters
            const NetDefinition& definition() const {
                return _definition;
            }
            std::span<const Partition> partitions() const {
                return _partitions;
            }
            std::span<Partition> partitions() {
                return _partitions;
            }
            std::span<const real_t> weights() const {
                return _weights;
            }
            // Find topological ranks of a validated topology with Kahn's algorithm
            static std::optional<std::vector<index_t>> find_topological_ranks(const Topology &topology) {
                std::vector<std::vector<index_t>> rx_indices(topology.neuron_count);
                std::vector<int_t> visits_left(topology.neuron_count, 0);
                for (const auto &[tx_index, rx_index] : topology.connections) {
                    rx_indices[tx_index].push_back(rx_index);
                    ++visits_left[rx_index];
                }
                std::vector<index_t> visited_indices;
                for (index_t neuron_index{0}; neuron_index < topology.neuron_count; ++neuron_index) {
                    if (visits_left[neuron_index] == 0) {
                        visited_indices.push_back(neuron_index);
                    }
                }
                int_t visited_count{0};
                std::vector<index_t> topo_ranks(topology.neuron_count, 0);
                while (not visited_indices.empty()) {
                    const auto visited_index = visited_indices.back();
                    visited_indices.pop_back();
                    topo_ranks[visited_index] = visited_count++;
                    for (const auto &rx_index : rx_indices[visited_index]) {
                        if (--visits_left[rx_index] == 0) {
                            visited_indices.push_back(rx_index);
                        }
                    }
                }
                if (visited_count != topology.neuron_count) {
                    return std::nullopt;
                }
                return topo_ranks;
            }
        private:
            // Check for duplicate neuron indices
            static bool has_duplicate_index(const std::span<const index_t> indices) {
                std::unordered_set<index_t> seen;
                for (const auto &index : indices) {
                    if (not seen.insert(index).second) {
                        return true;
                    }
                }
                return false;
            }
            // Check for duplicate connections
            static bool has_duplicate_connection(const std::span<Connection> connections) {
                std::unordered_map<IndexPair, index_t, IndexPairHash> hash_map;
                for (const auto &[connection_index, connection] : connections | std::views::enumerate) {
                    const auto [_, inserted] = hash_map.try_emplace(std::pair{connection.rx_index, connection.tx_index}, connection_index);
                    if (not inserted) {
                        return true;
                    }
                }
                return false;
            }
            // Group connections sharing the same rx into partitions
            static std::vector<Partition> make_partitions(const std::span<Connection> connections) {
                std::ranges::sort(connections, [] (const auto &lhs, const auto &rhs) { return std::tie(lhs.rx_index, lhs.tx_index) < std::tie(rhs.rx_index, rhs.tx_index); });
                std::vector<Partition> partitions;
                index_t connection_begin{0};
                while (connection_begin < std::ssize(connections)) {
                    const auto &rx_index = connections[connection_begin].rx_index;
                    auto connection_end = connection_begin + 1;
                    while ((connection_end < std::ssize(connections)) and (connections[connection_end].rx_index == rx_index)) {
                        ++connection_end;
                    }
                    partitions.push_back({.rx_index = rx_index, .connection_begin = connection_begin, .connection_end = connection_end});
                    connection_begin = connection_end;
                }
                return partitions;
            }
        private:
            // Data members
            bool _trained{false};
            NetDefinition _definition{};
            std::vector<real_t> _weights{};
            std::vector<Partition> _partitions{};
    };
}
