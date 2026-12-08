#pragma once
#include <algorithm>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>
#include "hnnet/types.h"

namespace hnnet {
    struct Connection {
        index_t tx_index;
        index_t rx_index;
    };
    ////////////////////
    // Topology class //
    ////////////////////
    class Topology {
        public:
            // Get the neuron count
            int_t neuron_count() const {
                return _neuron_count;
            }
            // Get the connections
            std::span<const Connection> connections() const {
                return _connections;
            }
            // Create new neurons
            std::vector<index_t> new_neurons(const int_t count) {
                if (count < 0) {
                    throw std::invalid_argument("Topology::new_neurons: invalid count!");
                }
                if (count > std::numeric_limits<int_t>::max() - _neuron_count) {
                    throw std::overflow_error("Topology::new_neurons: neuron count overflow!");
                }
                const auto neuron_end = _neuron_count + count;
                auto indices = std::views::iota(_neuron_count, neuron_end) | std::ranges::to<std::vector<index_t>>();
                _neuron_count = neuron_end;
                return indices;
            }
            // Connect neurons (cartesian product)
            void connect(IndexRange auto &&tx_indices, IndexRange auto &&rx_indices) {
                for (const auto &tx_index : tx_indices) {
                    for (const auto &rx_index : rx_indices) {
                        add_connection({.tx_index = tx_index, .rx_index = rx_index});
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
                    throw std::invalid_argument("Topology::zip_connect: size error!");
                }
            }
            // Sort connections by receiver and transmitter
            void sort_connections() {
                std::ranges::sort(_connections, [] (const auto &lhs, const auto &rhs) { return std::tie(lhs.rx_index, lhs.tx_index) < std::tie(rhs.rx_index, rhs.tx_index); });
            }
        private:
            // Validate and add one connection
            void add_connection(const Connection connection) {
                if ((connection.tx_index < 0) or (connection.tx_index >= _neuron_count) or
                    (connection.rx_index < 0) or (connection.rx_index >= _neuron_count)) {
                    throw std::out_of_range("Topology::connect: connection index out-of-range!");
                }
                if (not _connection_set.insert({connection.tx_index, connection.rx_index}).second) {
                    throw std::invalid_argument("Topology::connect: duplicate connection!");
                }
                _connections.push_back(connection);
            }
            // Data members
            int_t _neuron_count{0};
            std::vector<Connection> _connections;
            std::unordered_set<IndexPair, IndexPairHash> _connection_set;
    };
}
