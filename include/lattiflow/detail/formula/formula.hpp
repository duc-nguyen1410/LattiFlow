// Formulas of the user (Formula in lattiflow.hpp), evaluated in every cell: the reactions of the scalars
// (Solver::set_reaction) and the viscosity (Solver::set_viscosity). A formula is a list of operations on
// a small stack; a ready law is one operation that takes its constants from the list, and alone it is
// evaluated without the loop. One kernel evaluates all of them: a new formula needs no compilation.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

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
  // R_s per time step at the position (x, y, z); value(k): the value of scalar k.
  template <class X, class Value>
  KOKKOS_FORCEINLINE_FUNCTION Real rate(int s, X x, X y, X z, const Value& value) const {
    return this->eval(begin[s], begin[s + 1], [&](int o, int k) {
      return o == Formula::Scalar ? Real(value(k)) : Real(o == Formula::X ? x : o == Formula::Y ? y : z);
    });
  }
};

// How fast the reactions change the n scalars c of a cell, per time step: the largest sum over j of
// |dR_s / dC_j|, as the mean slope over the step h[j]. rate(s, v): R_s at the values v.
template <class Rate>
KOKKOS_FUNCTION double reaction_speed_at(int n, const Rate& rate, double* c, const double* h) {
  double most = 0;
  for (int s = 0; s < n; ++s) {
    const double r = rate(s, c);
    double sum = 0;
    for (int j = 0; j < n; ++j) {
      const double v = c[j];
      c[j] = v + h[j];
      sum += Kokkos::fabs(rate(s, c) - r) / h[j];
      c[j] = v;
    }
    most = Kokkos::fmax(most, sum);
  }
  return most;
}

// Finite-volume scalars: the mean rates r[s] over a window of m time steps that starts at the values c. A step
// of the classical Runge-Kutta method for dC/dt = R(C) + T. T is what else changes the values, as in the window
// before, which led from `old` to c with per_step = 1 / (its steps); per_step = 0: not known, T = 0. All rates
// belong to the same values, so what one scalar loses the other gets.
template <class Real, class Rate>
KOKKOS_FUNCTION void window_rates(int n, const Rate& rate, const Real* c, const Real* old, Real per_step,
                                  Real m, Real* r) {
  Real rest[kMaxScalars], k[kMaxScalars], v[kMaxScalars];
  for (int s = 0; s < n; ++s) v[s] = Real(0.5) * (c[s] + old[s]);
  for (int s = 0; s < n; ++s) {
    rest[s] = per_step != Real(0) ? per_step * (c[s] - old[s]) - rate(s, v) : Real(0);
    r[s] = k[s] = 0;
  }
  for (int i = 0; i < 4; ++i) {
    const Real part = i == 0 ? Real(0) : i == 3 ? m : Real(0.5) * m;
    for (int s = 0; s < n; ++s) v[s] = c[s] + part * (k[s] + rest[s]);
    for (int s = 0; s < n; ++s) {
      k[s] = rate(s, v);
      r[s] += k[s] * (i == 0 || i == 3 ? Real(1) / Real(6) : Real(1) / Real(3));
    }
  }
}

// ---- on the host: what a formula reads, and whether every cell can evaluate it -------------------
// Entry j of a formula names a scalar in value[j].
inline bool formula_reads(const Formula& r, std::size_t j) {
  return r.op[j] == Formula::Scalar || r.op[j] >= Formula::Decay ||
         (j >= 2 && r.op[j - 2] == Formula::SecondOrder);
}
// The formula reads the value of scalar s.
inline bool formula_names(const Formula& r, int s) {
  for (std::size_t j = 0; j < r.op.size(); ++j)
    if (formula_reads(r, j) && int(r.value[j]) == s) return true;
  return false;
}
// An operation from `first` to `last` is in the formula.
inline bool formula_has(const Formula& r, int first, int last) {
  return std::any_of(r.op.begin(), r.op.end(), [=](int o) { return o >= first && o <= last; });
}
inline bool formula_has(const std::vector<Formula>& f, int first, int last) {
  return std::any_of(f.begin(), f.end(), [=](const Formula& r) { return formula_has(r, first, last); });
}
// The formula reads the position alone.
inline bool formula_is_fixed(const Formula& r) {
  return !formula_has(r, Formula::Scalar, Formula::Scalar) &&
         !formula_has(r, Formula::ShearRate, Formula::ShearRate) &&
         !formula_has(r, Formula::Decay, Formula::SecondOrder);
}

inline void check_formula_size(std::size_t n, const char* what, const char* whose) {
  if (n > std::size_t(kMaxFormulaOps))
    throw std::invalid_argument(std::string("lattiflow::") + what + ": " + whose + " " + std::to_string(n) +
                                " operations, at most " + std::to_string(kMaxFormulaOps) + " are possible");
}
// Known operations, the stack within its limits, the scalars 0 .. scalars - 1. more: what it may read
// next to the position and the scalars.
enum { kReadsTime = 1, kReadsShearRate = 2, kReadsVelocity = 4 };
inline void check_formula(const Formula& r, const char* what, int more, int scalars) {
  const auto bad = [&](const std::string& why) {
    throw std::invalid_argument(std::string("lattiflow::") + what + ": " + why);
  };
  if (r.op.size() != r.value.size()) bad("op and value need the same length");
  const auto scalar = [&](std::size_t j) {
    const double v = r.value[j];
    if (!(v >= 0 && v < double(scalars)) || v != std::floor(v))
      bad("the formula reads scalar " + std::to_string(v) + ", there are " +
          std::to_string(scalars));
  };
  int t = 0;
  for (std::size_t j = 0; j < r.op.size(); ++j) {
    const int o = r.op[j];
    int need = 0;
    if (o < 0 || o > Formula::SecondOrder) bad("unknown operation " + std::to_string(o));
    if (o == Formula::Time && !(more & kReadsTime)) bad("the formula cannot read the time");
    if (o == Formula::ShearRate && !(more & kReadsShearRate)) bad("the formula cannot read the shear rate");
    if (o >= Formula::VelocityX && o <= Formula::VelocityZ && !(more & kReadsVelocity))
      bad("the formula cannot read the velocity");
    if (o >= Formula::Decay) {  // a ready law and its constants
      const std::size_t k = o == Formula::Decay ? 1 : 2;
      if (j + k >= r.op.size()) bad("a ready law without its constants");
      for (std::size_t i = 1; i <= k; ++i)
        if (r.op[j + i] != Formula::Constant) bad("a ready law without its constants");
      scalar(j);
      if (o == Formula::SecondOrder) scalar(j + 2);
      j += k;
      ++t;
    } else if (o <= Formula::Scalar) {
      if (o == Formula::Scalar) scalar(j);
      ++t;
    } else {
      need = o == Formula::Where ? 3 : o <= Formula::LessEqual ? 2 : 1;
      if (t < need) bad("an operation without its arguments");
      t -= need - 1;
    }
    if (t > kMaxFormulaStack) bad("the formula is nested too deeply");
  }
  if (!r.op.empty() && t != 1) bad("the formula must leave one value");
}
// The formulas of set_body_force_formula(), set_scalar_source_formula(), set_viscosity().
inline void check_force_formula(const std::vector<Formula>& force, int dim, int scalars) {
  if (!force.empty() && int(force.size()) != dim)
    throw std::invalid_argument("lattiflow::set_body_force_formula: one formula per component is needed");
  for (const Formula& f : force) {
    check_formula(f, "set_body_force_formula", kReadsTime | kReadsVelocity, scalars);
    check_formula_size(f.op.size(), "set_body_force_formula", "a component has");
  }
}
inline void check_source_formula(const Formula& source, int scalars) {
  check_formula(source, "set_scalar_source_formula", kReadsTime, scalars);
  for (int s = 0; s < scalars; ++s)
    if (formula_names(source, s))
      throw std::invalid_argument("lattiflow::set_scalar_source_formula: a source that depends on a scalar "
                                  "is a reaction (set_reaction)");
  check_formula_size(source.op.size(), "set_scalar_source_formula", "the formula has");
}
inline void check_viscosity_formula(const Formula& nu, double lowest, double highest, int scalars) {
  check_formula(nu, "set_viscosity", kReadsShearRate, scalars);
  check_formula_size(nu.op.size(), "set_viscosity", "the formula has");
  if (!(lowest > 0.0 && highest >= lowest && std::isfinite(highest)))
    throw std::invalid_argument("lattiflow::set_viscosity: the limits must be 0 < lowest <= highest");
}
// The reaction that scalar s gets; the scalars of a solver, each with its `reaction`.
template <class Scalars>
void check_reaction(const Formula& reaction, const Scalars& scalars, int s) {
  check_formula(reaction, "set_reaction", 0, int(scalars.size()));
  std::size_t ops = reaction.op.size();
  for (int k = 0; k < int(scalars.size()); ++k)
    if (k != s) ops += scalars[k].reaction.op.size();
  check_formula_size(ops, "set_reaction", "the reactions of all scalars have");
  for (int k = 0; k < int(scalars.size()); ++k) {
    if (scalars[k].fv && !scalars[s].fv && !reaction.op.empty())
      throw std::logic_error("lattiflow::set_reaction: scalar " + std::to_string(s) + " has ScalarScheme::Lattice "
                             "and scalar " + std::to_string(k) + " a finite-volume scheme: give scalar " +
                             std::to_string(s) + " a finite-volume scheme too");
    if (formula_names(reaction, k) && scalars[k].fv != scalars[s].fv)
      throw std::logic_error("lattiflow::set_reaction: the reaction of the finite-volume scalar " +
                             std::to_string(s) + " reads scalar " + std::to_string(k) +
                             ", which has ScalarScheme::Lattice: give it a finite-volume scheme too");
  }
}
// Scalar s reacts, or a reaction reads its value.
template <class Scalars>
bool in_reaction(const Scalars& scalars, int s) {
  return !scalars[s].reaction.op.empty() || std::any_of(scalars.begin(), scalars.end(), [s](const auto& sc) {
    return formula_names(sc.reaction, s);
  });
}
// The reactions as passed to the kernels.
template <class Real, class Scalars>
Reactions<Real> pack_reactions(const Scalars& scalars) {
  Reactions<Real> k;
  int n = 0;
  for (int s = 0; s < kMaxScalars; ++s) {
    k.begin[s] = short(n);
    if (s >= int(scalars.size())) continue;
    const Formula& r = scalars[s].reaction;
    for (std::size_t j = 0; j < r.op.size(); ++j, ++n) {
      k.op[n] = static_cast<signed char>(r.op[j]);
      k.val[n] = Real(r.value[j]);
      if (formula_reads(r, j) && int(r.value[j]) != s) k.mixed = true;
    }
  }
  k.begin[kMaxScalars] = short(n);
  return k;
}

}  // namespace lattiflow::detail
