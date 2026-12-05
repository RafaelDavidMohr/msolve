/* This file is part of msolve.
 *
 * msolve is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 2 of the License, or
 * (at your option) any later version.
 *
 * msolve is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with msolve.  If not, see <https://www.gnu.org/licenses/>
 *
 * Authors:
 * Jérémy Berthomieu
 * Christian Eder
 * Rafael Mohr
 * Mohab Safey El Din */

/* This implementation is based on the rational function interpolation
 * implementation by Weijia Wang in AlgebraicSolving.jl (src/interp/), see
 * <https://github.com/algebraic-solving/AlgebraicSolving.jl>. */

/* Rational parametrizations of systems with parameters z_1, ..., z_r, by
 * specialization and interpolation. The sections below are in the order
 * of msolve_parametric.c, each one only uses the ones before it:
 *   1. output: rational parametrizations over Fp(z_1, ..., z_r),
 *   2. specialization points,
 *   3. interpolation of rational functions,
 *   4. input system with specialized parameters. */

#ifndef MSOLVE_PARAMETRIC_H
#define MSOLVE_PARAMETRIC_H

#include <flint/nmod.h>
#include <flint/nmod_vec.h>
#include <flint/nmod_poly.h>
#include <flint/nmod_mpoly.h>
#include <flint/ulong_extras.h>
#include "./msolve-data.h"
#include "../neogb/data.h"

typedef ulong CF_p; // for flint compatibility

/***********************************************************
 * 1. Output: rational parametrizations over Fp(z_1, ..., z_r)
 ***********************************************************/

/* Univariate polynomial in t over Fp(z_1, ..., z_r): the coefficient of
 * t^i is coeffs[2*i] / coeffs[2*i+1]. The nmod_mpoly_ctx_t is not stored. */
typedef struct{
  deg_t length;         /* number of coefficients, -1 if unset */
  deg_t alloc;          /* number of coefficients allocated */
  nmod_mpoly_t *coeffs; /* 2 * alloc entries */
} nmod_ratfunc_upoly_struct;
typedef nmod_ratfunc_upoly_struct nmod_ratfunc_upoly_t[1];

/* Rational parametrization over Fp(z_1, ..., z_r), as mpz_param_t but with
 * nmod_ratfunc_upoly_t polynomials, all over one nmod_mpoly_ctx_t (not
 * stored). */
typedef struct{
  nvars_t nvars; /* number of variables */
  deg_t nsols;   /* degree of elim */
  len_t dquot;   /* dimension of the quotient ring */
  deg_t dim;     /* dimension of the ideal */
  nmod_ratfunc_upoly_t elim;
  nmod_ratfunc_upoly_t denom;
  nmod_ratfunc_upoly_t *coords; /* nvars - 1 coordinates */
} fp_param_with_parameters_struct;
typedef fp_param_with_parameters_struct fp_param_with_parameters_t[1];

/***********************************************************
 * 2. Specialization points
 ***********************************************************/

/* Smallest field characteristic accepted for systems with parameters: the
 * specialization points are drawn at random in Fp and a point is unlucky
 * with probability about (degree of the unlucky points) / p, so p must be
 * large. Overridable with -DPARAMETRIC_MIN_FIELD_CHAR=... */
#ifndef PARAMETRIC_MIN_FIELD_CHAR
#define PARAMETRIC_MIN_FIELD_CHAR ((int64_t)1 << 25)
#endif

/* Number of bad points in a row (a coefficient of the input vanishes
 * there) after which msolve gives up: then the whole line the points lie
 * on is most likely bad. Must stay below p - 1, which
 * PARAMETRIC_MIN_FIELD_CHAR ensures. Overridable with
 * -DPARAMETRIC_MAX_BAD_POINTS=... */
#ifndef PARAMETRIC_MAX_BAD_POINTS
#define PARAMETRIC_MAX_BAD_POINTS 10
#endif

/* Specialization points z = t * (y_1, ..., y_{r-1}, 1), r = nparams. The
 * grid points (directions) (y_1, ..., y_{r-1}) form a tensor grid,
 * enumerated in row-major order (first grid variable slowest), which is
 * the order compute_newton_interpolant expects the values in. All grid
 * points share the scaling factors: the k-th point on each of them uses
 * t = ts[k], unless point_tracker_reject_last_point changed ts[k] after
 * this grid point was done.
 * The degrees of the grid are unknown at first: the grid then only has
 * its first grid point, so all points lie on one line (the line of the
 * degree search). point_tracker_set_degrees adds the other grid points;
 * the first grid point and the scaling factors stay. */
typedef struct {
  nvars_t nparams;    /* r */
  deg_t *grid_deg;    /* r - 1 degree bounds (last parameter always set to
                       * 1), -1 while unknown */
  CF_p **grid;        /* grid[k]: the grid_deg[k] + 1 values of y_{k+1},
                       * a single one while the degrees are unknown */
  slong ngridpoints;  /* number of grid points, 1 while the degrees are
                       * unknown */
  slong gridpoint;    /* row-major index of the current grid point */
  slong ray_pos;      /* index of the next point on the current ray */
  int new_grid_point; /* 1: move to the next direction first */
  CF_p *ts;           /* scaling factors drawn so far */
  slong nts;
  slong ts_alloc;
  nmod_t mod;
} point_tracker_struct;
typedef point_tracker_struct point_tracker_t[1];

/* Out: P with unknown degrees; its first grid point is random, with
 *      nonzero coordinates. */
void point_tracker_init(point_tracker_t P, nvars_t nparams, nmod_t mod,
                        flint_rand_t state);

void point_tracker_clear(point_tracker_t P);

/* In:  grid_deg, nparams - 1 degree bounds >= 0.
 * Out: grid[k] has grid_deg[k] + 1 values, pairwise distinct and nonzero;
 *      grid[k][0] is the value from before, so the first grid point does
 *      not change, nor do the scaling factors, the current grid point and
 *      the position on it.
 * Assumes: the degrees of P are unknown; grid_deg[k] + 1 <= p - 1, the
 *      number of nonzero values. */
void point_tracker_set_degrees(point_tracker_t P, const deg_t *grid_deg,
                               flint_rand_t state);

/* In:  P; if P->new_grid_point = 1, the point is the first one on the next
 *      grid point (and new_grid_point is reset to 0).
 * Out: z (nparams entries) = t * (y_1, ..., y_{r-1}, 1), y the current
 *      grid point, t = ts[k] for the k-th point on it; t is drawn when first
 *      needed (random, nonzero, distinct from the previous ones). Returns 0,
 *      or 1 if there is no next grid point (z, t and P unchanged), which is
 *      always the case while the degrees are unknown.
 * Assumes: nparams >= 1; fewer than p - 1 scaling factors. */
int point_tracker_next(CF_p *z, CF_p *t, point_tracker_t P,
                       flint_rand_t state);

/* Rejects the last point given by point_tracker_next (e.g. a bad point),
 * so that the k-th point on a grid point stays at ts[k].
 * Out: the t of the last point, ts[k], replaced by a new one (random,
 *      nonzero, distinct from the previous ones, the rejected t included);
 *      the next point is the k-th one again, with the new t. The grid
 *      points done before used the old ts[k]: data computed from ts (as
 *      univariate_interp_data_t) must be computed again.
 * Assumes: point_tracker_next gave a point on the current grid point since
 *      it was entered or since the last rejection; fewer than p - 1
 *      scaling factors. */
void point_tracker_reject_last_point(point_tracker_t P, flint_rand_t state);

/***********************************************************
 * 3. Interpolation of rational functions
 ***********************************************************/

/* Data for interpolating one rational function c(z) = P(z) / Q(z) in the
 * parameters, normalized so that Q(0) = 1 (the random shift of
 * parametric_input_data_t makes Q(0) != 0 with high probability). On the
 * ray z = t * (y, 1) of a grid point y = (y_1, ..., y_{r-1}):
 *   c(t * (y, 1)) = sum_k P_k(y, 1) t^k / (1 + sum_{k >= 1} Q_k(y, 1) t^k),
 * where P_k, Q_k are the homogeneous parts of degree k of P, Q. These
 * coefficients, read off the univariate reconstruction on each ray, are
 * stored here, to interpolate P_k(y, 1) and Q_k(y, 1) on the grid. */
typedef struct {
  deg_t deg_num;     /* total degree of P (its degree in t on a generic
                      * ray), -1 if c = 0 */
  deg_t deg_denom;   /* total degree of Q */
  CF_p **num_vals;   /* num_vals[k][g] = P_k(y_g, 1) for 0 <= k <= deg_num
                      * and g < ngridpoints, y_g the grid point g (in
                      * row-major order, as compute_newton_interpolant
                      * expects) */
  CF_p **denom_vals; /* denom_vals[k - 1][g] = Q_k(y_g, 1) for
                      * 1 <= k <= deg_denom (Q_0 = 1 is not stored) */
} rational_interpolant_struct;
typedef rational_interpolant_struct rational_interpolant_t[1];

/* Multivariate interpolation on the grid of a point tracker (recursive
 * Newton).
 * In:  P, r = P->nparams; vals[g], the value at grid point g of P, for
 *      g < P->ngridpoints (row-major order, as P->gridpoint).
 * Out: interpolant, the polynomial in the grid variables y_1, ..., y_{r-1}
 *      with deg_{y_{k+1}} <= P->grid_deg[k] taking the values vals, where
 *      y_{k+1} is variable k of ctx; the constant vals[0] if r = 1.
 * Assumes: the degrees of P are set; r - 1 <= nvars(ctx); ctx has the
 *      modulus of P; vals reduced mod p; interpolant initialized with
 *      ctx. */
void compute_newton_interpolant(const CF_p *vals, const point_tracker_t P,
                                nmod_mpoly_t interpolant,
                                const nmod_mpoly_ctx_t ctx);

/* Precomputed data for univariate interpolation on the arguments
 * t_0, ..., t_{len-1}. Read-only after init, so it can be shared.
 * Uses FLINT internals (_nmod_poly_tree_*, _nmod_poly_interpolation_weights,
 * _nmod_poly_interpolate_nmod_vec_fast_precomp; written for FLINT 3.6). */
typedef struct {
  slong len;          /* number of arguments */
  nn_ptr *tree;       /* subproduct tree */
  nn_ptr weights;     /* interpolation weights */
  nmod_poly_t master; /* prod (t - t_i) */
} univariate_interp_data_struct;
typedef univariate_interp_data_struct univariate_interp_data_t[1];

void univariate_interp_data_init(univariate_interp_data_t data,
                                 const CF_p *ts, slong len, nmod_t mod);

void univariate_interp_data_clear(univariate_interp_data_t data);

/* Rational function reconstruction with a known degree bound.
 * In:  data on N = 2d + 1 arguments t_i; vals[i] = f(t_i).
 * Out: num / denom = f as reduced fraction. Returns 0 if denom(0) != 0, then
 *      denom(0) = 1; returns 1 if denom(0) = 0, then num and denom are
 *      only defined up to a common constant.
 * Assumes: N odd, t_i pairwise distinct; f = P / D with deg P, deg D <= d
 *      and D(t_i) != 0; num, denom distinct, initialized with modulus p.
 * Uses FLINT internals (through data). */
int interpolate_univariate_ratfunc_from_data(const univariate_interp_data_t data,
					     const CF_p *vals,
					     nmod_poly_t num, nmod_poly_t denom);

/* Number of new points that must agree with a candidate to stop the
 * search below (zeta). Overridable with -DN_STABLE_POINTS_TO_STOP=... */
#ifndef N_STABLE_POINTS_TO_STOP
#define N_STABLE_POINTS_TO_STOP 2
#endif

/* Search for a univariate rational function of unknown degree, run on the
 * random linear combination f = sum_j lambda[j] c_j of ncoeffs functions. */
typedef struct {
  len_t ncoeffs;        /* number of functions c_j */
  CF_p *lambda;         /* random nonzero coefficients, drawn by init */
  nmod_poly_t F;        /* interpolant of f at all points */
  nmod_poly_t master;   /* prod (t - t_i) over all points */
  nmod_poly_t num, den; /* current candidate */
  int have_cand;        /* 1 if there is a current candidate */
  int cand_pole_at_0;   /* 1 if den(0) = 0, otherwise den(0) = 1 */
  slong npts;           /* number of points added */
  slong ncand;          /* number of points the candidate was computed from;
                         * the npts - ncand later points agreed with it */
  CF_p *vals;           /* vals[i * ncoeffs + j] = c_j(t_i), t_i the i-th
                         * point added */
  slong vals_alloc;     /* number of points vals has room for */
} ratfunc_search_struct;
typedef ratfunc_search_struct ratfunc_search_t[1];

void ratfunc_search_init(ratfunc_search_t S, len_t ncoeffs, nmod_t mod,
                         flint_rand_t state);

void ratfunc_search_clear(ratfunc_search_t S);

/* In:  t; vals[j] = c_j(t) for j < ncoeffs.
 * Out: vals stored as the values of point S->npts in S->vals (S->npts is
 *      then incremented). Returns 1 if N_STABLE_POINTS_TO_STOP points
 *      (this one included) have agreed with the current candidate, 0 if
 *      more points are needed, -1 if t was added before (S unchanged).
 * Assumes: t and vals reduced mod p; no denominator of a c_j vanishes
 *      at t. */
int ratfunc_search_add_point(ratfunc_search_t S, CF_p t, const CF_p *vals);

/* Out: num / den, the current candidate. Returns 0 if den(0) = 1, 1 if
 *      den(0) = 0 (num and den only defined up to a common constant), -1
 *      if there is no candidate (num and den unchanged).
 * Assumes: num, den distinct, initialized with modulus p. */
int ratfunc_search_get(nmod_poly_t num, nmod_poly_t den,
                       const ratfunc_search_t S);

/***********************************************************
 * 4. Input system with specialized parameters
 ***********************************************************/

/* TODO: undo the shift. The parametrization interpolated from the
 * specializations is the one of the input system at z + shift: at the
 * end, its numerators and denominators must be composed with
 * z -> z - shift to get the parametrization of the input system. */

/* The input data that msolve_trace_with_parameters imports into bs_qq:
 * the system with its parameters specialized at z + shift for a point z,
 * or the arrays of gens themselves if there are no parameters. The random
 * shift makes the denominators of the parametrization nonzero at z = 0
 * (with high probability), as the interpolation along the lines
 * t * (y, 1) needs. */
typedef struct {
  int32_t nvars;        /* number of variables, without the parameters */
  int32_t ngens;        /* number of generators */
  int32_t nterms;       /* number of terms of all generators together */
  int32_t *lens;        /* number of terms of each generator */
  int32_t *exps;        /* nvars exponents per term */
  void *cfs;            /* coefficients, stored as in gens->cfs, or
                         * gens->mpz_cfs over QQ; with parameters, their
                         * values at z + shift */
  nmod_mpoly_t *coeffs; /* nterms coefficients as polynomials in the
                         * parameters; NULL if there are no parameters,
                         * lens, exps and cfs then belong to gens */
  CF_p *shift;          /* one value per parameter; NULL if there are no
                         * parameters */
} parametric_input_data_struct;
typedef parametric_input_data_struct parametric_input_data_t[1];

/* In:  gens, whose last nparams variables are parameters; state, for the
 *      shift; ctx, with nparams variables and modulus gens->field_char
 *      (state and ctx are not used if nparams = 0).
 * Out: if nparams = 0, input aliases the arrays of gens, coeffs = NULL
 *      and shift = NULL.
 *      Otherwise input is the system in the first gens->nvars - nparams
 *      variables: the terms of a generator with the same exponents in
 *      these variables are merged, input->coeffs[k] is the coefficient
 *      of term k as a polynomial in the parameters, terms whose
 *      coefficient cancels and then generators without terms are
 *      dropped; input->shift holds nparams random values mod p, drawn
 *      from state; input->cfs is allocated, but only set by
 *      parametric_input_data_specialize.
 * Assumes: 0 <= nparams < gens->nvars; if nparams > 0,
 *      0 < gens->field_char < 2^31, gens->ngens > 0 and every generator
 *      has a term. */
void parametric_input_data_init(parametric_input_data_t input,
                                const data_gens_ff_t *gens, nvars_t nparams,
                                flint_rand_t state,
                                const nmod_mpoly_ctx_t ctx);

/* Frees what parametric_input_data_init allocated, nothing if
 * input->coeffs = NULL. */
void parametric_input_data_clear(parametric_input_data_t input,
                                 const nmod_mpoly_ctx_t ctx);

/* In:  z, the values of the nparams parameters, reduced mod p.
 * Out: input->cfs[k] = input->coeffs[k](z + input->shift) for every term
 *      k. Returns 1 if one of them is 0 (z is a bad point, input->cfs is
 *      then only partially set), 0 otherwise. Does nothing and returns 0
 *      if input->coeffs = NULL.
 * Assumes: input and ctx as set up by parametric_input_data_init. */
int parametric_input_data_specialize(parametric_input_data_t input,
                                     const CF_p *z,
                                     const nmod_mpoly_ctx_t ctx);

#endif
