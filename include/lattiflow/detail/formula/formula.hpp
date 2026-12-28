// Formulas of the user (Formula in lattiflow.hpp), evaluated in every cell: the reactions of the scalars
// (Solver::set_reaction) and the viscosity (Solver::set_viscosity). A formula is a list of operations on
// a small stack; a ready law is one operation that takes its constants from the list, and alone it is
// evaluated without the loop. One kernel evaluates all of them: a new formula needs no compilation.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

template <class Real>
struct Program {
  int size = 0;
  signed char op[kMaxFormulaOps] = {};
  Real val[kMaxFormulaOps] = {};

  Program() = default;
  explicit Program(const Formula& f) : size(int(f.op.size())) {
    for (int j = 0; j < size; ++j) {
      op[j] = static_cast<signed char>(f.op[j]);
      val[j] = Real(f.value[j]);
    }
  }

  // The ready law at entry j; the entries after it are its constants.
  KOKKOS_FORCEINLINE_FUNCTION bool is_law(int j) const { return op[j] >= Formula::Decay; }
  KOKKOS_FORCEINLINE_FUNCTION int law_size(int j) const { return op[j] == Formula::Decay ? 2 : 3; }
  template <class Input>
  KOKKOS_FORCEINLINE_FUNCTION Real law(int j, const Input& input) const {
    const Real a = input(Formula::Scalar, int(val[j])), k = val[j + 1];
    if (op[j] == Formula::Decay) return -k * a;
    if (op[j] == Formula::Logistic) return k * a * (Real(1) - a * val[j + 2]);
    if (op[j] == Formula::MichaelisMenten) return -k * a / (val[j + 2] + a);
    return k * a * input(Formula::Scalar, int(val[j + 2]));  // SecondOrder
  }

  // The formula in the entries [b, e); input(o, s): the value of the operation o from X to Scalar, for
  // Scalar that of scalar s.
  template <class Input>
  KOKKOS_FORCEINLINE_FUNCTION Real eval(int b, int e, const Input& input) const {
    if (is_law(b) && b + law_size(b) == e) return law(b, input);  // a law alone: no loop
    Real st[kMaxFormulaStack];
    int t = -1;
    for (int j = b; j < e; ++j) {
      switch (op[j]) {
        case Formula::Constant: st[++t] = val[j]; break;
        case Formula::X: case Formula::Y: case Formula::Z: case Formula::Time: case Formula::ShearRate:
        case Formula::VelocityX: case Formula::VelocityY: case Formula::VelocityZ: case Formula::Scalar:
          st[++t] = input(int(op[j]), int(val[j]));
          break;
        case Formula::Add: --t; st[t] += st[t + 1]; break;
        case Formula::Subtract: --t; st[t] -= st[t + 1]; break;
        case Formula::Multiply: --t; st[t] *= st[t + 1]; break;
        case Formula::Divide: --t; st[t] /= st[t + 1]; break;
        case Formula::Power: --t; st[t] = Kokkos::pow(st[t], st[t + 1]); break;
        case Formula::Minimum: --t; st[t] = st[t + 1] < st[t] ? st[t + 1] : st[t]; break;
        case Formula::Maximum: --t; st[t] = st[t + 1] > st[t] ? st[t + 1] : st[t]; break;
        case Formula::Less: --t; st[t] = Real(st[t] < st[t + 1]); break;
        case Formula::LessEqual: --t; st[t] = Real(st[t] <= st[t + 1]); break;
        case Formula::Where: t -= 2; st[t] = st[t] != Real(0) ? st[t + 1] : st[t + 2]; break;
        case Formula::Exp: st[t] = Kokkos::exp(st[t]); break;
        case Formula::Log: st[t] = Kokkos::log(st[t]); break;
        case Formula::Sqrt: st[t] = Kokkos::sqrt(st[t]); break;
        case Formula::Sin: st[t] = Kokkos::sin(st[t]); break;
        case Formula::Cos: st[t] = Kokkos::cos(st[t]); break;
        case Formula::Tanh: st[t] = Kokkos::tanh(st[t]); break;
        case Formula::Abs: st[t] = Kokkos::fabs(st[t]); break;
        default: st[++t] = law(j, input); j += law_size(j) - 1; break;  // a ready law in a formula
      }
    }
    return st[0];
  }
};

// The reactions of all scalars, copied into the kernels: scalar s has the entries
// [begin[s], begin[s + 1]).
template <class Real>
struct Reactions : Program<Real> {
  bool mixed = false;  // a reaction reads another scalar than its own
  short begin[kMaxScalars + 1] = {};

  KOKKOS_FORCEINLINE_FUNCTION bool on(int s) const { return begin[s + 1] > begin[s]; }
  // R_s per time step at cell (x, y, z); value(k): the value of scalar k.
  template <class Value>
  KOKKOS_FORCEINLINE_FUNCTION Real rate(int s, int x, int y, int z, const Value& value) const {
    return this->eval(begin[s], begin[s + 1], [&](int o, int k) {
      return o == Formula::Scalar ? Real(value(k)) : Real(o == Formula::X ? x : o == Formula::Y ? y : z);
    });
  }
};

}  // namespace lattiflow::detail
