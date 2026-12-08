#pragma once
#include "hnnet/activation.h"

namespace hnnet {
    //////////////////
    // Neuron class //
    //////////////////
    class Neuron {
        public:
            // Constructor
            explicit Neuron(const Activation activation) : _activation(activation) {}
            // Get the activation function
            const Activation& activation() const {
                return _activation;
            }
            // Activate neuron (calculate activation value), returns the computed signal
            real_t activate(const real_t weighted_sum) const {
                return _activation(weighted_sum);
            }
        private:
            // Data members
            Activation _activation;
    };
}
