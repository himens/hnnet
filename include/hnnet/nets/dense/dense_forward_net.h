#pragma once
#include <cstddef>
#include <utility>
#include "hnnet/activations/identity.h"
#include "hnnet/nets/dag/dag_net.h"
#include "hnnet/nets/dense/layer.h"
#include "hnnet/topology.h"

namespace hnnet::net {
    ///////////////////////////
    // DenseForwardNet class //
    ///////////////////////////
    class DenseForwardNet final : public DAGNet {
        public:
            class View : public DAGNet::View {
                private:
                    friend class DenseForwardNet;
                    // Construct a dense-forward view.
                    explicit View(DenseForwardNet &net) : DAGNet::View(net) {}
            };
            // Constructor
            template <dense::LayerType... Layers>
                requires (sizeof...(Layers) >= 2)
                explicit DenseForwardNet(const Layers &...layers) : DAGNet(make_definition(layers...)) {}
            // Create a dense-forward view of the network.
            View view() {
                return View(*this);
            }
        private:
            // Make dense network definition
            template <dense::LayerType... Layers>
                requires (sizeof...(Layers) >= 2)
                static NetDefinition make_definition(const Layers &...layers) {
                    Topology topology;
                    std::vector<Activation> activations;
                    NeuronIndices indices;
                    auto new_neurons = [&topology, &activations] (const int_t count, const auto &activation) {
                        auto neuron_indices = topology.new_neurons(count);
                        for (int_t count_index{0}; count_index < count; ++count_index) {
                            activations.emplace_back(activation);
                        }
                        return neuron_indices;
                    };
                    auto connect_layer = [&topology, &new_neurons, &biases = indices.biases] (const auto &tx_indices, const auto &layer) {
                        const auto bias_indices = layer.biased ? new_neurons(1, activation::Identity{}) : std::vector<index_t>{};
                        auto rx_indices = new_neurons(layer.size, layer.activation);
                        topology.connect(tx_indices, rx_indices);
                        if (layer.biased) {
                            topology.connect(bias_indices, rx_indices);
                            biases.push_back(bias_indices.front());
                        }
                        return rx_indices;
                    };
                    indices.inputs = new_neurons(layers...[0].size, layers...[0].activation);
                    [&]<size_t... LayerIndex>(std::index_sequence<LayerIndex...>) {
                        ((indices.outputs = connect_layer(LayerIndex == 0 ? indices.inputs : indices.outputs, layers...[LayerIndex + 1])), ...);
                    }(std::make_index_sequence<sizeof...(Layers) - 1>{});
                    return {std::move(topology), std::move(activations), std::move(indices)};
                }
    };
}
