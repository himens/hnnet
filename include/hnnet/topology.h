#pragma once
#include <limits>
#include <ranges>
#include <stdexcept>
#include <vector>
#include "hnnet/types.h"

namespace hnnet {
    struct Connection {
        index_t tx_index;
        index_t rx_index;
    };  
    struct Topology {
        // Data members
        int_t neuron_count{0};
        std::vector<Connection> connections;
         // Create new neurons
        std::vector<index_t> new_neurons(const int_t count) {
            if ((count < 0) or (neuron_count < 0)) {
                throw std::invalid_argument("Topology::new_neurons: invalid count!");
            }
            if (count > std::numeric_limits<int_t>::max() - neuron_count) {
                throw std::overflow_error("Topology::new_neurons: neuron count overflow!");
            }
            const auto neuron_end = neuron_count + count;
            auto indices = std::views::iota(neuron_count, neuron_end) | std::ranges::to<std::vector<index_t>>();
            neuron_count = neuron_end;
            return indices;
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
