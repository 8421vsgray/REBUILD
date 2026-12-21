"""Semismooth Newton projection onto the uniform transport polytope."""

import torch


class SemismoothNewtonProjector:
    """Solve the dual projection problem with an active-set Newton iteration.

    The dual potentials u and v recover the primal plan as [X - u[:, None]
    - v[None, :]]_+. Fixing the final entry of v removes the additive gauge.
    """

    @staticmethod
    @torch.no_grad()
    def _dykstra_projection(matrix, marginal, max_iter, tol):
        """Apply Dykstra corrections for row sums, column sums and nonnegativity."""
        x = matrix
        n = x.shape[0]
        row_correction = torch.zeros_like(x)
        column_correction = torch.zeros_like(x)
        nonnegativity_correction = torch.zeros_like(x)
        target = torch.as_tensor(marginal, dtype=x.dtype, device=x.device)
        iterations = 0
        for iteration in range(max(int(max_iter), 1)):
            iterations = iteration + 1
            y = x + row_correction
            x_next = y + ((target - y.sum(dim=1)) / float(n))[:, None]
            row_correction = y - x_next

            y = x_next + column_correction
            x_next = y + ((target - y.sum(dim=0)) / float(n))[None, :]
            column_correction = y - x_next

            y = x_next + nonnegativity_correction
            x = y.clamp_min(0.0)
            nonnegativity_correction = y - x
            residual = torch.maximum(
                (x.sum(dim=1) - target).abs().amax(),
                (x.sum(dim=0) - target).abs().amax(),
            )
            if residual <= tol:
                break
        return x, iterations

    @staticmethod
    @torch.no_grad()
    def _componentwise_newton_direction(x, u, v, support, row_residual, col_residual):
        """Fix one dual gauge per connected component of the active support."""
        n = x.shape[0]
        support_cpu = support.to(dtype=torch.bool).detach().cpu()
        row_to_cols = [
            torch.nonzero(support_cpu[i], as_tuple=False).flatten().tolist() for i in range(n)
        ]
        col_to_rows = [
            torch.nonzero(support_cpu[:, j], as_tuple=False).flatten().tolist() for j in range(n)
        ]
        seen_rows = [False] * n
        seen_cols = [False] * n
        components = []
        for start_row in range(n):
            if seen_rows[start_row] or not row_to_cols[start_row]:
                continue
            rows = []
            cols = []
            row_queue = [start_row]
            seen_rows[start_row] = True
            while row_queue:
                i = row_queue.pop()
                rows.append(i)
                for j in row_to_cols[i]:
                    if not seen_cols[j]:
                        seen_cols[j] = True
                        cols.append(j)
                        for next_i in col_to_rows[j]:
                            if not seen_rows[next_i]:
                                seen_rows[next_i] = True
                                row_queue.append(next_i)
            components.append((rows, cols))
        if len(components) <= 1 or any(len(r) == 0 or len(c) == 0 for r, c in components):
            return None

        delta_u = torch.zeros_like(u)
        delta_v = torch.zeros_like(v)
        for rows, cols in components:
            row_indices = torch.as_tensor(rows, dtype=torch.long, device=x.device)
            column_indices = torch.as_tensor(cols, dtype=torch.long, device=x.device)
            # Keep the last column potential fixed within each component.
            free_columns = column_indices[:-1]
            row_degree = support.index_select(0, row_indices).sum(dim=1)
            inverse_row_degree = row_degree.reciprocal()
            if free_columns.numel() > 0:
                block = support.index_select(0, row_indices).index_select(1, free_columns)
                col_degree = (
                    support.index_select(0, row_indices).index_select(1, column_indices).sum(dim=0)
                )
                schur = (
                    torch.diag(col_degree[:-1]) - (block.t() * inverse_row_degree[None, :]) @ block
                )
                rhs = col_residual.index_select(0, free_columns) - block.t() @ (
                    inverse_row_degree * row_residual.index_select(0, row_indices)
                )
                cholesky_factor, info = torch.linalg.cholesky_ex(schur, check_errors=False)
                if not bool((info == 0).all()):
                    return None
                column_step = torch.linalg.solve_triangular(
                    cholesky_factor.t(),
                    torch.linalg.solve_triangular(cholesky_factor, rhs[:, None], upper=False),
                    upper=True,
                ).squeeze(1)
                delta_v[free_columns] = column_step
                delta_u[row_indices] = inverse_row_degree * (
                    row_residual.index_select(0, row_indices) - block @ column_step
                )
            else:
                delta_u[row_indices] = inverse_row_degree * row_residual.index_select(
                    0, row_indices
                )
        return delta_u, delta_v

    @staticmethod
    @torch.no_grad()
    def _solve_schur_cg(
        support,
        col_degree,
        inverse_row_degree,
        rhs,
        ridge,
        max_iter=24,
    ):
        """Solve the reduced Schur system by matrix-free conjugate gradients."""
        n = support.shape[0]
        m = n - 1
        if m <= 0:
            return rhs.new_zeros((0,))
        edge_rows, edge_cols = torch.nonzero(support[:, :-1] > 0.0, as_tuple=True)
        edge_cols = edge_cols.to(dtype=torch.long)
        edge_rows = edge_rows.to(dtype=torch.long)

        def matvec(value):
            row_sums = torch.zeros(n, dtype=value.dtype, device=value.device)
            row_sums.scatter_add_(0, edge_rows, value.index_select(0, edge_cols))
            weighted = inverse_row_degree * row_sums
            column_sums = torch.zeros(m, dtype=value.dtype, device=value.device)
            column_sums.scatter_add_(0, edge_cols, weighted.index_select(0, edge_rows))
            return col_degree[:-1] * value - column_sums + float(ridge) * value

        result = torch.zeros_like(rhs)
        residual = rhs - matvec(result)
        direction = residual.clone()
        residual_norm_sq = torch.dot(direction, direction).clamp_min(torch.finfo(rhs.dtype).eps)
        for _ in range(max(int(max_iter), 1)):
            schur_product = matvec(direction)
            step = residual_norm_sq / torch.dot(direction, schur_product).clamp_min(
                torch.finfo(rhs.dtype).eps
            )
            result = result + step * direction
            residual = residual - step * schur_product
            next_residual_norm_sq = torch.dot(residual, residual)
            beta = next_residual_norm_sq / residual_norm_sq.clamp_min(torch.finfo(rhs.dtype).eps)
            direction = residual + beta * direction
            residual_norm_sq = next_residual_norm_sq
        return result

    @staticmethod
    @torch.no_grad()
    def _dual_objective(plan, u, v, target):
        """Evaluate the convex dual objective up to a constant."""
        return 0.5 * plan.square().sum() + target * (u.sum() + v.sum())

    @staticmethod
    @torch.no_grad()
    def project(
        matrix,
        marginal,
        max_iter=200,
        relative_tol=1.0e-3,
        schur_ridge=1.0e-6,
        fallback_iters=100,
        retry_with_stronger_ridge=True,
        dual_warm_start=None,
        fast_full_step=False,
        sparse_schur=False,
        sparse_schur_iters=24,
        adaptive_ridge=False,
        active_warm_start=None,
        active_set_margin=0.0,
        dual_merit_guard=False,
        dual_merit_tol=1.0e-6,
    ):
        """Project a square matrix with both marginal vectors equal to a constant."""
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Euclidean transport projection requires a square matrix")
        n = matrix.shape[0]
        if n == 1:
            return matrix.new_full((1, 1), float(marginal)), {
                "solver": "trivial",
                "iterations": 0,
                "relative_residual": 0.0,
                "active_state": torch.ones_like(matrix, dtype=torch.bool),
            }

        x = matrix
        target = torch.as_tensor(marginal, dtype=x.dtype, device=x.device)
        total_target = target * float(n)
        # Exact affine projection: include the total-mass correction.
        row_error = x.sum(dim=1) - target
        col_error = x.sum(dim=0) - target
        total_error = x.sum() - total_target
        affine = (
            x
            - row_error[:, None] / float(n)
            - col_error[None, :] / float(n)
            + total_error / float(n * n)
        )
        affine_residual = torch.maximum(
            (affine.sum(dim=1) - target).abs().amax(),
            (affine.sum(dim=0) - target).abs().amax(),
        )
        tol = target.abs().clamp_min(1.0e-12) * float(relative_tol)
        if affine.amin() >= -tol and affine_residual <= tol:
            return affine.clamp_min(0.0), {
                "solver": "affine",
                "iterations": 0,
                "relative_residual": float((affine_residual / target).detach().cpu()),
                "active_state": (affine > 0.0).detach(),
            }

        # Shift the dual gauge without changing the recovered plan.
        warm_started = False
        if (
            dual_warm_start is not None
            and isinstance(dual_warm_start, (tuple, list))
            and len(dual_warm_start) == 2
            and tuple(dual_warm_start[0].shape) == (n,)
            and tuple(dual_warm_start[1].shape) == (n,)
            and dual_warm_start[0].device == x.device
            and dual_warm_start[1].device == x.device
        ):
            u = dual_warm_start[0].to(dtype=x.dtype).clone()
            v = dual_warm_start[1].to(dtype=x.dtype).clone()
            if torch.isfinite(u).all() and torch.isfinite(v).all():
                warm_started = True
            else:
                warm_started = False

        if not warm_started:
            # X-u-v equals the affine solution for this dual initialization.
            u = row_error / float(n)
            v = col_error / float(n) - total_error / float(n * n)

        gauge_shift = v[-1].clone()
        u = u + gauge_shift
        v = v - gauge_shift
        identity = torch.eye(n - 1, dtype=x.dtype, device=x.device) if not sparse_schur else None
        accepted = False
        final_plan = None
        final_residual = None
        componentwise_used = False
        permutation_fast_path = 0
        initial_support = None
        if (
            active_warm_start is not None
            and tuple(active_warm_start.shape) == tuple(x.shape)
            and active_warm_start.device == x.device
            and active_warm_start.dtype == torch.bool
        ):
            initial_support = active_warm_start

        for iteration in range(max(int(max_iter), 1)):
            y = x - u[:, None] - v[None, :]
            plan = y.clamp_min(0.0)
            if not torch.isfinite(plan).all():
                break
            row_residual = plan.sum(dim=1) - target
            col_residual = plan.sum(dim=0) - target
            residual = torch.maximum(row_residual.abs().amax(), col_residual.abs().amax())
            final_plan, final_residual = plan, residual
            if residual <= tol:
                accepted = True
                break

            # Use the positive KKT support for the generalized Hessian.
            support_mask = y > 0.0
            if initial_support is not None and iteration == 0:
                # Retain previous edges only within the KKT boundary band.
                support_mask = support_mask | (initial_support & (y >= -float(active_set_margin)))
            support = support_mask.to(dtype=x.dtype)
            row_degree = support.sum(dim=1)
            col_degree = support.sum(dim=0)
            # A zero degree makes the reduced Newton system singular.
            if row_degree.amin() <= 0.0 or col_degree.amin() <= 0.0:
                break

            # A permutation support decouples the Newton system into scalar corrections.
            if bool(((row_degree == 1.0).all() & (col_degree == 1.0).all())):
                u = u + row_residual
                permutation_fast_path += 1
                continue

            reduced_support = support[:, :-1]
            inverse_row_degree = row_degree.reciprocal()
            rhs = col_residual[:-1] - reduced_support.t() @ (inverse_row_degree * row_residual)

            # A disconnected support may require a separate gauge per component.
            residual_norm_sq = row_residual.square().sum() + col_residual.square().sum()
            best_u, best_v, best_norm_sq = u, v, residual_norm_sq
            current_dual = SemismoothNewtonProjector._dual_objective(plan, u, v, target)
            dual_limit = current_dual + float(dual_merit_tol) * (1.0 + current_dual.abs())
            try:
                # Use Cholesky for a positive definite Schur system and LU otherwise.
                if sparse_schur:
                    reduced_delta_v = SemismoothNewtonProjector._solve_schur_cg(
                        support,
                        col_degree,
                        inverse_row_degree,
                        rhs,
                        schur_ridge,
                        max_iter=sparse_schur_iters,
                    )
                else:
                    schur_core = (
                        torch.diag(col_degree[:-1])
                        - (reduced_support.t() * inverse_row_degree[None, :]) @ reduced_support
                    )
                    schur = schur_core + float(schur_ridge) * identity
                    cholesky_factor, cholesky_status = torch.linalg.cholesky_ex(
                        schur, check_errors=False
                    )
                    if bool((cholesky_status == 0).all()):
                        reduced_delta_v = torch.linalg.solve_triangular(
                            cholesky_factor.t(),
                            torch.linalg.solve_triangular(
                                cholesky_factor, rhs[:, None], upper=False
                            ),
                            upper=True,
                        ).squeeze(1)
                    else:
                        reduced_delta_v = torch.linalg.solve(schur, rhs)
            except RuntimeError:
                break
            delta_v = torch.zeros_like(v)
            delta_v[:-1] = reduced_delta_v
            delta_u = inverse_row_degree * (row_residual - reduced_support @ reduced_delta_v)
            if fast_full_step:
                full_trial = (x - (u + delta_u)[:, None] - (v + delta_v)[None, :]).clamp_min(0.0)
                full_row = full_trial.sum(dim=1) - target
                full_col = full_trial.sum(dim=0) - target
                full_norm_sq = full_row.square().sum() + full_col.square().sum()
                full_dual = SemismoothNewtonProjector._dual_objective(
                    full_trial, u + delta_u, v + delta_v, target
                )
                full_ok = full_norm_sq < residual_norm_sq
                if dual_merit_guard:
                    full_ok = full_ok & (full_dual <= dual_limit)
                if full_ok:
                    u = u + delta_u
                    v = v + delta_v
                    continue
            # Evaluate all line search candidates in one batch.
            alphas = torch.as_tensor(
                (1.0, 0.5, 0.25, 0.125, 1.0 / 64.0),
                dtype=x.dtype,
                device=x.device,
            )
            trial_u = u[None, :] + alphas[:, None] * delta_u[None, :]
            trial_v = v[None, :] + alphas[:, None] * delta_v[None, :]
            trial = (x[None, :, :] - trial_u[:, :, None] - trial_v[:, None, :]).clamp_min(0.0)
            trial_row = trial.sum(dim=2) - target
            trial_col = trial.sum(dim=1) - target
            trial_norms_sq = trial_row.square().sum(dim=1) + trial_col.square().sum(dim=1)
            trial_dual = 0.5 * trial.square().sum(dim=(1, 2)) + target * (
                trial_u.sum(dim=1) + trial_v.sum(dim=1)
            )
            acceptable = trial_norms_sq < residual_norm_sq
            if dual_merit_guard:
                acceptable = acceptable & (trial_dual <= dual_limit)
            ranked_norms = torch.where(
                acceptable, trial_norms_sq, torch.full_like(trial_norms_sq, float("inf"))
            )
            best_index = ranked_norms.argmin()
            candidate_norm_sq = ranked_norms[best_index]
            if candidate_norm_sq < best_norm_sq:
                best_u = trial_u[best_index]
                best_v = trial_v[best_index]
                best_norm_sq = candidate_norm_sq
            if best_norm_sq >= residual_norm_sq:
                component_direction = SemismoothNewtonProjector._componentwise_newton_direction(
                    x, u, v, support, row_residual, col_residual
                )
                if component_direction is None:
                    break
                component_du, component_dv = component_direction
                component_trial_u = u[None, :] + alphas[:, None] * component_du[None, :]
                component_trial_v = v[None, :] + alphas[:, None] * component_dv[None, :]
                component_plan = (
                    x[None, :, :] - component_trial_u[:, :, None] - component_trial_v[:, None, :]
                ).clamp_min(0.0)
                component_row_residual = component_plan.sum(dim=2) - target
                component_col_residual = component_plan.sum(dim=1) - target
                component_norms_sq = component_row_residual.square().sum(
                    dim=1
                ) + component_col_residual.square().sum(dim=1)
                component_objective = 0.5 * component_plan.square().sum(dim=(1, 2)) + target * (
                    component_trial_u.sum(dim=1) + component_trial_v.sum(dim=1)
                )
                component_accepted = component_norms_sq < residual_norm_sq
                if dual_merit_guard:
                    component_accepted = component_accepted & (component_objective <= dual_limit)
                component_scores = torch.where(
                    component_accepted,
                    component_norms_sq,
                    torch.full_like(component_norms_sq, float("inf")),
                )
                component_index = component_scores.argmin()
                if not torch.isfinite(component_scores[component_index]):
                    break
                u = component_trial_u[component_index]
                v = component_trial_v[component_index]
                componentwise_used = True
            else:
                u, v = best_u, best_v

        if accepted:
            return final_plan, {
                "solver": "newton",
                "iterations": iteration + 1,
                "relative_residual": float((final_residual / target).detach().cpu()),
                "warm_started": warm_started,
                "active_fraction": float((plan > 0.0).to(dtype=x.dtype).mean().detach().cpu()),
                "componentwise_newton": componentwise_used,
                "permutation_fast_path": permutation_fast_path,
                "dual_state": (u.detach(), v.detach()),
                "active_state": (plan > 0.0).detach(),
            }

        # Retry a stalled Newton solve with stronger regularization.
        if retry_with_stronger_ridge and float(schur_ridge) < 1.0e-2:
            if adaptive_ridge:
                ridge_candidates = [
                    max(float(schur_ridge) * 10.0, 1.0e-7),
                    max(float(schur_ridge) * 100.0, 1.0e-6),
                    1.0e-2,
                ]
                ridge_candidates = list(dict.fromkeys(ridge_candidates))
            else:
                ridge_candidates = [1.0e-2]
            for retry_ridge in ridge_candidates:
                retry_plan, retry_stats = SemismoothNewtonProjector.project(
                    matrix,
                    marginal,
                    max_iter=max_iter,
                    relative_tol=relative_tol,
                    schur_ridge=retry_ridge,
                    fallback_iters=fallback_iters,
                    retry_with_stronger_ridge=False,
                    dual_warm_start=None,
                    fast_full_step=fast_full_step,
                    sparse_schur=False,
                    sparse_schur_iters=sparse_schur_iters,
                    adaptive_ridge=False,
                )
                retry_is_feasible = retry_stats["solver"] not in {
                    "fallback",
                    "projection_failure",
                } and float(retry_stats.get("relative_residual", float("inf"))) <= float(
                    relative_tol
                )
                if retry_is_feasible:
                    retry_stats["solver"] = "newton_ridge_retry"
                    retry_stats["ridge_used"] = retry_ridge
                    return retry_plan, retry_stats

        fallback, fallback_iterations = SemismoothNewtonProjector._dykstra_projection(
            matrix, target, fallback_iters, tol
        )
        fallback_residual = torch.maximum(
            (fallback.sum(dim=1) - target).abs().amax(),
            (fallback.sum(dim=0) - target).abs().amax(),
        )
        # Mark the uniform fallback as failed so GW retains its last feasible plan.
        if not torch.isfinite(fallback_residual) or fallback_residual > tol:
            uniform_plan = torch.full_like(matrix, float(marginal) / float(n))
            return uniform_plan, {
                "solver": "projection_failure",
                "iterations": int(fallback_iterations),
                "relative_residual": float((fallback_residual / target).detach().cpu()),
                "warm_started": warm_started,
                "active_fraction": float((fallback > 0.0).to(dtype=x.dtype).mean().detach().cpu()),
                "active_state": (fallback > 0.0).detach(),
            }
        return fallback, {
            "solver": "fallback",
            "iterations": int(fallback_iterations),
            "relative_residual": float((fallback_residual / target).detach().cpu()),
            "warm_started": warm_started,
            "active_fraction": float((fallback > 0.0).to(dtype=x.dtype).mean().detach().cpu()),
            "active_state": (fallback > 0.0).detach(),
        }
