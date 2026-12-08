#pragma once
#include <stdexcept>
#include <utility>
#include "hnnet/nnet.h"

namespace hnnet::net {
    ////////////////////////
    // RecurrentNet class //
    ////////////////////////
    class RecurrentNet : public NNet {
        public:
            class View : public NNet::View {
                protected:
                    explicit View(RecurrentNet &net) : NNet::View(net) {}
                private:
                    friend class RecurrentNet;
            };
            // Constructor
            explicit RecurrentNet(NetDefinition definition) : NNet(std::move(definition)) {
                if (find_topological_ranks(this->definition().topology)) {
                    throw std::invalid_argument("RecurrentNet::RecurrentNet: net must contain a cycle!");
                }
            }
            // Create a view of the net
            View view() {
                return View(*this);
            }
    };
}
