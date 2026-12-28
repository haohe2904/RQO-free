RQO-free
========

MATLAB code for the paper

    A globally and superlinearly convergent QO-free method for nonlinear
    optimization on Riemannian manifolds

    Chunming Tang, Hao He, Wen Huang, Jinbao Jian, and Ruyun Li


Manopt dependency
-----------------

The numerical experiments use Manopt 8.0 for MATLAB. The toolbox is not
included in this repository. Download it from [the Manopt website](https://www.manopt.org/)
and place the extracted toolbox folder in the repository root under the
name `manopt`, alongside `clients` and `solvers`.

The file `manopt/importmanopt.m` should then be present. Run the demos from
the repository root in MATLAB so that the scripts can find the toolbox.


1. Methods compared
-------------------

The accuracy and robustness experiments compare RQO-free with the following
methods on all three test problems.

    RSQO          Riemannian sequential quadratic optimization
    RALM          Riemannian augmented Lagrangian method
    REPM-LQH      Riemannian exact penalty method with LQH smoothing
    REPM-LSE      Riemannian exact penalty method with log-sum-exp smoothing
    RIPM          Riemannian primal-dual interior-point method
    SN-MALM-I     Semismooth Newton manifold augmented Lagrangian method
                  with line search I
    SN-MALM-II    The same method with line search II

For nonnegative PCA and stable linear system identification, we also compare
with RIPTRM, a Riemannian primal-dual interior-point trust-region method.
RIPTRM applies to inequality-constrained problems only. The matrix completion
problem also has explicit equality constraints.


2. Demo files
-------------

### Fixed-rank matrix completion

    demo_fixedrank_acc.m
        Compares the accuracy of the methods on a single instance.
    demo_fixedrank_rub.m
        Compares success rates and solution times across problem sizes.
    demo_fixedrank_init_time.m
        Compares the initialization times of REPM-LQH and SN-MALM-I.
    demo_fixedrank_sensitivity.m
        Examines how parameter choices affect the performance of RQO-free.
    demo_fixedrank_localfigure.m
        Plots the KKT residual and the distance to the final iterate.
        Reports the active constraints and the reduced Hessian spectrum.
    demo_fixedrank_retraction_domain.m
        Checks the singular-value gap at each retraction evaluation and
        reports bounds observed along the RQO-free iterates.

### Nonnegative principal component analysis (PCA)

    demo_Oblique_acc.m
        Compares the accuracy of the methods on a single instance.
    demo_Oblique_rub.m
        Compares success rates and solution times across problem sizes.
    demo_Oblique_init_time.m
        Compares the initialization times of REPM-LQH and SN-MALM-I.

### Stable linear system identification

    demo_StableIdentification_acc.m
        Compares the accuracy of the methods from a common starting point.
    demo_StableIdentification_rub.m
        Compares success rates and solution times across starting points.
    demo_stable_iterate_bounds.m
        Reports the largest iterate norm and the smallest eigenvalues
        observed for the positive definite factors in RQO-free.


3. Solver files in solvers/
---------------------------

    QP_free_rank2.m, QP_free_rank2_mex.m
        RQO-free for fixed-rank matrix completion.
    QP_free_rank2_plot.m, QP_free_rank2_mex_plot.m
        Record iteration histories for matrix completion.
    qo_fixedrank_endpoint_diagnostics.m
        Examines the active constraints and reduced Hessian at the final iterate.
    QP_free_Oblique.m, QP_free_Oblique_mex.m
        RQO-free for nonnegative PCA on the oblique manifold.
    QP_free_StableIdentification.m
        RQO-free for stable linear system identification.

    SQP.m                           RSQO
    almbddmultiplier.m              RALM
    exactpenaltyViaSmoothinglqh.m   REPM-LQH
    exactpenaltyViaSmoothinglse.m   REPM-LSE
    run_qofree_ripm.m               Interface to RIPM in ripm/
    run_qofree_almssn.m             SN-MALM-I and SN-MALM-II
    run_stable_almssn.m             SN-MALM for system identification
    run_qofree_riptrm.m             RIPTRM
    run_oblique_riptrm.m            RIPTRM interface for PCA


4. Experiment files in clients/
-------------------------------

    client_fixedrank_acc.m, client_fixedrank_rub.m
        Set up and run the matrix completion experiments.
    client_fixedrank_plot.m
        Collects convergence histories for the matrix completion solvers.
    client_ob_acc.m, client_ob_rub.m
        Set up and run the nonnegative PCA experiments.
    client_stable_identification.m
        Runs the solver comparisons for stable linear system identification.
    stable_identification_problem.m
        Loads the benchmark data and constructs the identification problem.
    stable_identification_options.m, stable_identification_baselines.m
        Provide the shared experiment and baseline solver configurations.
    rosenbrock_riptrm_problem.m
        Defines the optional Rosenbrock benchmark.
    rub_compare.m
        Runs the robustness comparisons for matrix completion and PCA.
    rub_timer.m, rub_summary.m
        Record when each method reaches a KKT target and summarize the results.
    time_init_pair.m
        Compares two initialization methods using the same starting points.


5. Supporting files and folders
-------------------------------

    importconstrained.m
        Adds the project folders to the MATLAB search path.
    benchmarks/StableIdentification/
        Contains observations, constraints, and starting points.
    fix_rank_functions/
        Provides tangent-space projections and fixed-rank matrix operations.
    connectors/
        Contains LAPACK interfaces and the MEX build script generate_mex.m.
    supportingfunctions/
        Provides constraint evaluation routines and a Riemannian L-BFGS solver.


Contact: <mahehao@mail.scut.edu.cn>
