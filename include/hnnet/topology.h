#pragma once
#include <vector>
#include "hnnet/neuron.h"

namespace hnnet {
    struct Connection {
        index_t tx_index;
        index_t rx_index;
    };  
    struct Topology {
        // Data members
        std::vector<Neuron> neurons;
        std::vector<Connection> connections;
         // Create new neurons
        template <ActivationType ActivationFunction>
            std::vector<index_t> new_neurons(const int_t count, const NeuronType &type, const ActivationFunction &activation) {
                if (count < 0) {
                    throw std::invalid_argument("NNet::new_neurons: invalid count!");
                }
                for (int_t count_index{0}; count_index < count; ++count_index) {
                    neurons.push_back(Neuron{type, Activation{activation}});
                }
                const index_t neuron_end = std::ssize(neurons);
                return std::views::iota(neuron_end - count, neuron_end) | std::ranges::to<std::vector<index_t>>();
            }
        // Connect neurons (cartesian product)
        void connect(IndexRange auto &&tx_indices, IndexRange auto &&rx_indices) {
            for (const auto &tx_index : tx_indices) {
                for (const auto &rx_index : rx_indices) {
                    connections.push_back({.tx_index = tx_index, .rx_index = rx_index});
                }
            }
        }
        // Connect neurons (zip)
        void zip_connect(IndexRange auto &&tx_indices, IndexRange auto &&rx_indices) {
            auto tx_iterator = std::ranges::begin(tx_indices);
            auto rx_iterator = std::ranges::begin(rx_indices);
            while ((tx_iterator != std::ranges::end(tx_indices)) and (rx_iterator != std::ranges::end(rx_indices))) {
                connect(std::views::single(*tx_iterator), std::views::single(*rx_iterator));
                ++tx_iterator;
                ++rx_iterator;
            }
            if ((tx_iterator != std::ranges::end(tx_indices)) or (rx_iterator != std::ranges::end(rx_indices))) {
                throw std::invalid_argument("NNet::zip_connect: size error!");
            }
        }
    };
}
