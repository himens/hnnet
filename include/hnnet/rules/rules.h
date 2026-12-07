#pragma once
#include "hnnet/rules/hebb.h"
#include "hnnet/rules/perceptron.h"
#include "hnnet/rules/backprop/backprop.h"
#include "hnnet/rules/backprop/omp/backend.h"
#include "hnnet/rules/backprop/omp/optimizers/momentum.h"
#include "hnnet/rules/backprop/omp/optimizers/rprop.h"
#ifdef METAL
#include "hnnet/rules/backprop/metal/backend.h"
#include "hnnet/rules/backprop/metal/optimizers/momentum.h"
#include "hnnet/rules/backprop/metal/optimizers/rprop.h"
#endif
