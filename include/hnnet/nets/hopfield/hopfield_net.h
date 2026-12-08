#pragma once
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
#include "hnnet/activations/bipolar_step.h"
#include "hnnet/nets/recurrent/recurrent_net.h"
#include "hnnet/rules/hebb.h"

namespace hnnet::net {
    ///////////////////////
    // HopfieldNet class //
    ///////////////////////
    class HopfieldNet final : public RecurrentNet {
        public:
            class View : public RecurrentNet::View {
                private:
                    friend class HopfieldNet;
                    explicit View(HopfieldNet &net) : RecurrentNet::View(net) {}
            };
            // Constructor
            explicit HopfieldNet(const int_t size) : RecurrentNet(make_definition(size)) {}
            // Create a view of the net
            View view() {
                return View(*this);
            }
            // Store patterns using autoassociative Hebbian learning
            void train(const DatasetType auto &patterns) {
                NNet::train(TrainingData{std::span{patterns}, std::span{patterns}}, rule::Hebb{});
            }
        private:
            // Make Hopfield network definition
            static NetDefinition make_definition(const int_t size) {
                if (size < 2) {
                    throw std::invalid_argument("HopfieldNet::HopfieldNet: size must be at least 2!");
                }
                Topology topology;
                NeuronIndices indices;
                indices.inputs = topology.new_neurons(size);
                indices.outputs = indices.inputs;
                for (const auto tx_index : indices.inputs) {
                    for (const auto rx_index : indices.outputs) {
                        if (tx_index != rx_index) {
                            topology.connect(std::views::single(tx_index), std::views::single(rx_index));
                        }
                    }
                }
                std::vector<Activation> activations(size, Activation{activation::BipolarStep{}});
                return {std::move(topology), std::move(activations), std::move(indices)};
            }
    };
}
