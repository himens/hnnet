#pragma once
#include "hnnet/nets/dag/dag_net.h"
#include "hnnet/nets/dag/update/omp/backend.h"
#include "hnnet/nets/dense/dense_forward_net.h"
#include "hnnet/nets/dense/layer.h"
#include "hnnet/nets/dense/update/omp/backend.h"
#include "hnnet/nets/hopfield/hopfield_net.h"
#include "hnnet/nets/recurrent/recurrent_net.h"
#ifdef METAL
#include "hnnet/nets/dense/update/metal/backend.h"
#endif
