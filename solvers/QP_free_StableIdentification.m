function [x, cost, residual, diagnostics] = QP_free_StableIdentification(problem, x, options)
% QO-free on a manifold with inequalities c(x) = -problem.g(x) <= 0.

%% Initialization and parameters
M = problem.M;
tangentDim = M.dim();
leastSquaresModel = isfield(problem, 'qoGaussNewton');
hasValidityCheck = isfield(problem, 'valid');

gaussNewtonThreshold = 1e-4;
cor_tol = 1e-5;
nu = 2.3;
varrho = 2.4;
kappa = 0.55;
tau = 0.8;
sigma = 0.4;
varsigma = 0.5;
ls_max_steps = 40;

c = -problem.g(x);
numIneq = numel(c);
multipliers = zeros(numIneq,1);
gamma = 0.1*ones(numIneq,1);
cost = problem.cost(x);
clock = tic;
printedDecade = Inf;
recordBounds = nargout > 3;
if recordBounds
    diagnostics = struct('maxFrobeniusNorms',zeros(1,4), ...
        'minEigenvalues',inf(1,2),'numIterates',0);
    diagnostics = updateBounds(diagnostics,x);
end

%% Main loop
for iter = 0:options.maxiter
    %% Lagrangian gradient and KKT stopping criteria
    egrad = problem.egrad(x);
    egradLag = M.lincomb(x,1,egrad,-1,problem.gegrad(x,multipliers));
    gradLag = M.egrad2rgrad(x,egradLag);
    residual = kktResidual(M,x,gradLag,c,multipliers);
    if isfield(options,'rubRecord'), options.rubRecord(residual); end
    done = residual <= options.tolKKTres || iter == options.maxiter ...
        || toc(clock) >= options.maxtime;

    nextDecade = floor(log10(residual));
    if iter > 0 && (options.verbosity == 2 || ...
            (options.verbosity >= 3 && (iter == 1 || nextDecade < printedDecade || done)) || ...
            (options.verbosity == 1 && (iter == 1 || done)))
        fprintf('Iter: %d, Cost: %f, KKT residual: %.4e, Time: %.4e\n', ...
            iter,cost,residual,toc(clock));
        printedDecade = nextDecade;
    end
    if done
        if residual <= options.tolKKTres
            stopReason = 'KKT tolerance';
        elseif iter == options.maxiter
            stopReason = 'iteration limit';
        else
            stopReason = 'time limit';
        end
        break;
    end

    %% Hessian, constraint gradients and coefficient matrix
    [encode,decode] = problem.coordinates(x);
    objectiveGradient = encode(M.egrad2rgrad(x,egrad));
    useGaussNewton = leastSquaresModel && residual > gaussNewtonThreshold;
    [Hessian,Gradc] = tangentMatrices(problem,x,multipliers,egradLag, ...
        encode,decode,tangentDim,numIneq,options.mineigval_correction,useGaussNewton);

    cGamma = hypot(c,gamma);
    alpha = c./cGamma+1;
    delta = 1./sqrt(cGamma.*(gamma+cGamma));
    beta = abs(c).*delta;
    solveDirection = qo_direction_solver(Hessian,Gradc,alpha,-sqrt(2)*beta);
    gradRhs = -objectiveGradient;

    %% First system: estimate the inequality multipliers
    step1 = solveDirection([gradRhs; zeros(numIneq,1)]);
    nextMultipliers = step1(tangentDim+1:end);

    %% Second system: correct negative multiplier estimates
    multiplierRhs = alpha.*min(nextMultipliers,0).^3;
    step2 = solveDirection([gradRhs; multiplierRhs]);
    mainStep = step2;

    %% Third system: perturb toward feasibility and combine directions
    dir2Norm = norm(step2(1:tangentDim));
    if leastSquaresModel
        % Bound the feasibility perturbation on large, nonlocal steps.
        dir2Norm = min(dir2Norm,1);
    end
    forcing = dir2Norm^nu;
    if forcing > 1e-16
        step3 = solveDirection([gradRhs; multiplierRhs-forcing*alpha]);
        slope2 = objectiveGradient'*step2(1:tangentDim);
        slope3 = objectiveGradient'*step3(1:tangentDim);
        theta = 1;
        if slope3 > tau*slope2
            theta = (1-tau)*slope2/(slope2-slope3);
        end
        mainStep = (1-theta)*step2+theta*step3;
    end
    if any(~isfinite(mainStep)) || any(~isfinite(nextMultipliers))
        stopReason = 'nonfinite direction or multipliers';
        break;
    end

    %% Convert the main direction to a tangent vector
    mainCoordinates = mainStep(1:tangentDim);
    mainNorm = norm(mainCoordinates);
    mainDirection = decode(mainCoordinates);

    %% Second-order correction near a KKT point
    correction = M.zerovec(x);
    modelMultipliers = mainStep(tangentDim+1:end);
    active = c+modelMultipliers >= 0;
    nearSolution = residual < cor_tol;
    if nearSolution && any(active)
        trialConstraints = -problem.g(M.retr(x,mainDirection));
        mismatch = abs(alpha(active)./(sqrt(2)*delta(active).*modelMultipliers(active))-1);
        if all(isfinite(mismatch))
            omega = max(mainNorm^varrho, ...
                max(mismatch)^kappa*mainNorm^2);
            % Give active inequalities a resolvable strict interior margin.
            omega = max(omega,128*eps(max(1,norm(c,inf))));
            correctionRhs = -trialConstraints(active)-omega;
            activeJacobian = Gradc(:,active)';
            correctionCoordinates = qo_second_order_correction( ...
                Hessian,activeJacobian,correctionRhs);
            if norm(correctionCoordinates) <= mainNorm
                correction = decode(correctionCoordinates);
            end
        end
    end

    %% Curvilinear line search
    slope = objectiveGradient'*mainCoordinates;
    accepted = false;
    roundoff = 32*eps(max(1,abs(cost)));
    for backtrack = 0:ls_max_steps-1
        stepSize = varsigma^backtrack;
        trial = M.retr(x,M.lincomb(x,stepSize,mainDirection,stepSize^2,correction));
        trialConstraints = -problem.g(trial);
        trialCost = problem.cost(trial);
        if ~all(isfinite(trialConstraints) & trialConstraints < 0) || ...
                ~isfinite(trialCost) || (hasValidityCheck && ~problem.valid(trial))
            continue;
        end
        armijoBound = sigma*stepSize*slope;
        decrease = trialCost-cost;
        if nearSolution && abs(armijoBound) <= roundoff && abs(decrease) <= roundoff
            % When cost differences are at roundoff, require KKT decrease
            % with the multipliers that will be used at the next iterate.
            trialELag = M.lincomb(trial,1,problem.egrad(trial), ...
                -1,problem.gegrad(trial,nextMultipliers));
            trialLag = M.egrad2rgrad(trial,trialELag);
            trialResidual = kktResidual(M,trial,trialLag,trialConstraints,nextMultipliers);
            accepted = trialResidual < (1-1e-3*stepSize)*residual;
        else
            accepted = decrease <= armijoBound;
        end
        if accepted, break; end
    end
    if ~accepted
        stopReason = 'line search';
        if options.verbosity > 0
            fprintf('QP_free stop: feasible Armijo step unavailable (iter %d, KKT residual %.4e)\n', ...
                iter,residual);
        end
        break;
    end

    %% Update the iterate and smoothing parameters
    x = trial;
    if recordBounds
        diagnostics = updateBounds(diagnostics,x);
    end
    c = trialConstraints;
    cost = trialCost;
    multipliers = nextMultipliers;
    gamma = min(max(max(nextMultipliers,mainNorm),realmin),50);
end
if recordBounds
    diagnostics.iterations = iter;
    diagnostics.stopReason = stopReason;
end
end

function diagnostics = updateBounds(diagnostics,x)
% x.R is the positive definite factor denoted Z in the paper.
factorNorms = [norm(x.J,'fro'),norm(x.R,'fro'),norm(x.Q,'fro')];
eigenvalues = [min(eig((x.R+x.R')/2)),min(eig((x.Q+x.Q')/2))];
diagnostics.maxFrobeniusNorms = max(diagnostics.maxFrobeniusNorms, ...
    [factorNorms,norm(factorNorms)]);
diagnostics.minEigenvalues = min(diagnostics.minEigenvalues,eigenvalues);
diagnostics.numIterates = diagnostics.numIterates + 1;
end

function [H,Gradc] = tangentMatrices(problem,x,multipliers,egradLag, ...
        encode,decode,tangentDim,numIneq,regularization,useGaussNewton)
% Gradc has one column per inequality, in the same coordinates as H.
if useGaussNewton
    [H,Gradc] = problem.qoGaussNewton(x);
    % Include curvature along directions invisible to the least-squares fit.
    H = (H+H')/2 + regularization*eye(tangentDim);
    return;
elseif isfield(problem,'qoMatrices')
    [H,Gradc] = problem.qoMatrices(x,multipliers);
else
    M = problem.M;
    coordinateBasis = eye(tangentDim);
    Gradc = zeros(tangentDim,numIneq);
    H = zeros(tangentDim);
    for k = 1:tangentDim
        direction = decode(coordinateBasis(:,k));
        Gradc(k,:) = -problem.dg(x,direction)';
        ehessLag = M.lincomb(x,1,problem.ehess(x,direction), ...
            -1,problem.gehess(x,multipliers,direction));
        H(:,k) = encode(M.ehess2rhess(x,egradLag,ehessLag,direction));
    end
end
H = qo_regularize_hessian((H+H')/2,regularization);
end

function value = kktResidual(M,x,gradLag,constraints,multipliers)
value = qofree_kkt_value(M.norm(x,gradLag),constraints,multipliers,[], ...
    qofree_manifold_violation(x,M.name()));
end
