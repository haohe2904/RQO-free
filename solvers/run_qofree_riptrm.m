function [x, cost, residual, info, success] = run_qofree_riptrm(problem, x, options, y)
% Obara, Okuno and Takeda, Algorithms 3.1 and 3.2 (tCG version).
% The RIPTRM callbacks use g >= 0. The other solvers in this project use c <= 0.
% gegrad(x,w) and gehess(x,w,p) differentiate w'*g(x) in the ambient space.
M = problem.M;
if isfield(problem, 'eq_constraint_cost') && ~isempty(problem.eq_constraint_cost)
    error('RIPTRM requires an inequality-only problem.');
end

defaults = struct('tolKKTres', 1e-15, 'maxiter', 100, 'maxtime', 240, ...
    'verbosity', 2, 'riptrm_maxinner', Inf, 'riptrm_initial_radius', []);
options = mergeOptions(defaults, options);
clock = tic;
g = problem.g(x);
g = g(:);
if nargin < 4 || isempty(y), y = ones(size(g)); end
y = y(:);
if isempty(g) || any(~isfinite(g) | g <= 0) || ...
        numel(y) ~= numel(g) || any(~isfinite(y) | y <= 0)
    error('RIPTRM requires finite, strictly positive g(x0) and y0.');
end

cost = problem.cost(x);
egrad = problem.egrad(x);
residual = kkt(x, g, y, egrad);
if isfield(options,'rubRecord'), options.rubRecord(residual); end
mu = 0.1;
maxRadius = 10;
if isempty(options.riptrm_initial_radius)
    if isfield(M, 'typicaldist')
        radius = M.typicaldist()/8;
    else
        radius = sqrt(M.dim())/8;
    end
else
    radius = options.riptrm_initial_radius;
end
if ~isscalar(radius) || ~isfinite(radius) || radius <= 0
    error('The initial trust region radius must be finite and positive.');
end
radius = min(radius, maxRadius);
% Allow a few rounding units per tangent coordinate in the step norm.
roundoff = 16*eps;
stepRoundoff = roundoff*max(1, sqrt(M.dim()));
iter = 0;
totalInner = 0;
naccepted = 0;
nrejected = 0;
lastDecade = Inf;
reason = '';
info = stats(0, 0);

while true
    timedOut = toc(clock) >= options.maxtime;
    if residual <= options.tolKKTres
        reason = 'KKT residual tolerance reached';
    elseif timedOut
        reason = 'Time limit reached';
    elseif iter >= options.maxiter && isempty(reason)
        reason = 'Max iter count reached';
    end
    decade = floor(log10(residual));
    v = options.verbosity;
    if iter > 0 && ((v == 3 && (iter == 1 || decade < lastDecade || ~isempty(reason))) || ...
            (v == 2 || v > 3) || (v == 1 && (iter == 1 || ~isempty(reason))))
        fprintf('Iter: %d, Subiter: %d, Cost: %f, KKT residual: %.4e, Time: %.4e\n', ...
            iter, totalInner, cost, residual, toc(clock));
        lastDecade = decade;
    end
    if ~isempty(reason), break; end

    iter = iter+1;
    ninner = 0;
    roundoffSteps = 0;
    % A rejected trial leaves the model at the current x and y intact.
    rebuild = true;
    while true
        if toc(clock) >= options.maxtime
            reason = 'Time limit reached';
            break;
        elseif ninner >= options.riptrm_maxinner
            reason = 'Inner iteration limit reached';
            break;
        elseif radius <= 0 || ~isfinite(radius)
            reason = 'Trust region radius collapsed';
            break;
        end
        if rebuild
            elag = M.lincomb(x, 1, egrad, -1, problem.gegrad(x, y));
            barrierGrad = M.egrad2rgrad(x, M.lincomb(x, 1, egrad, ...
                -1, problem.gegrad(x, mu./g)));
            H = @(p) hessianProduct(x, y, y./g, elag, p);
            barrier = cost - mu*sum(log(g));
        end
        [step, Hstep, hitBoundary, stopped] = truncatedCG(M, x, H, barrierGrad, radius, clock, options.maxtime);
        if stopped
            reason = 'Time limit reached';
            break;
        end
        ninner = ninner+1;
        totalInner = totalInner+1;
        xTrial = M.retr(x, step);
        gTrial = problem.g(xTrial);
        gTrial = gTrial(:);
        if any(~isfinite(gTrial) | gTrial <= 0) || ...
                (isfield(problem, 'valid') && ~problem.valid(xTrial))
            radius = 0.25*M.norm(x, step);
            nrejected = nrejected+1;
            rebuild = false;
            continue;
        end

        % Compute y+dy without subtracting and adding back the large y.
        yTrial = (mu - y.*problem.dg(x, step))./g;
        costTrial = problem.cost(xTrial);
        if ~isfinite(costTrial) || any(~isfinite(yTrial))
            radius = 0.25*radius;
            nrejected = nrejected+1;
            rebuild = false;
            continue;
        end
        egradTrial = problem.egrad(xTrial);
        stopInner = all(yTrial > 0) && ...
            norm(yTrial.*gTrial-mu) <= max(1e-3*mu, 1e-14) && ...
            kktStationarity(xTrial, yTrial, egradTrial) <= max(mu, 1e-14);
        if ~stopInner
            % Use a log-ratio for nearby g to avoid cancellation.
            relativeChange = (gTrial-g)./g;
            logChange = log(gTrial)-log(g);
            nearby = abs(relativeChange) < 0.5;
            logChange(nearby) = log1p(relativeChange(nearby));
            regularization = 1e3*eps*max(1, abs(barrier));
            actual = (cost-costTrial) + mu*sum(logChange) + regularization;
            predicted = -M.inner(x, barrierGrad, step) ...
                - 0.5*M.inner(x, step, Hstep) + regularization;
            if actual < 0.25*predicted || predicted <= 0 || ~isfinite(predicted)
                radius = 0.25*radius;
            elseif actual >= 0.75*predicted && hitBoundary
                radius = min(2*radius, maxRadius);
            end
            if ~(isfinite(actual) && predicted > 0 && actual > 0.1*predicted)
                nrejected = nrejected+1;
                rebuild = false;
                continue;
            end
            % Clip accepted multiplier estimates into the interval in (3.11).
            left = 0.5*min(min(y, mu./gTrial), 1);
            right = max(max(1e20, 1e20/mu), max(y, 1e20./gTrial));
            yTrial = min(max(yTrial, left), right);
        end

        % The reduction regularization can accept roundoff-sized steps
        % even when the barrier stationarity test remains unsatisfied.
        if ~stopInner && M.norm(x, step) <= stepRoundoff && ...
                norm(yTrial-y) <= roundoff*max(norm(y), norm(yTrial))
            roundoffSteps = roundoffSteps+1;
        else
            roundoffSteps = 0;
        end
        x = xTrial;
        y = yTrial;
        g = gTrial;
        cost = costTrial;
        egrad = egradTrial;
        naccepted = naccepted+1;
        rebuild = true;
        if stopInner
            break;
        elseif roundoffSteps >= 3
            reason = 'Barrier subproblem stagnated at floating-point precision';
            break;
        end
    end
    if ninner == 0
        % The budget expired before the first trust-region trial.
        iter = iter - 1;
        break;
    end
    residual = kkt(x, g, y, egrad);
    if isfield(options,'rubRecord'), options.rubRecord(residual); end
    info(end+1) = stats(iter, ninner); %#ok<AGROW>
    if isempty(reason)
        nextMu = max(1e-15, 0.5*mu^1.01);
        if nextMu == mu
            reason = 'Barrier parameter floor reached';
        else
            mu = nextMu;
            radius = max(radius, 1e-15);
        end
    end
end

success = residual <= options.tolKKTres;
info(end).time = toc(clock);
info(end).multipliers = y;
info(end).stoppingcriterion = reason;
if options.verbosity > 0
    fprintf('RIPTRM-tCG stop: %s (iter %d, subiter %d, KKT residual %.4e)\n', ...
        reason, iter, totalInner, residual);
end

    function v = hessianProduct(z, dual, weights, lagGrad, p)
        eh = M.lincomb(z, 1, problem.ehess(z, p), -1, problem.gehess(z, dual, p));
        rh = M.ehess2rhess(z, lagGrad, eh, p);
        weightedGrad = problem.gegrad(z, weights.*problem.dg(z, p));
        v = M.lincomb(z, 1, rh, 1, M.egrad2rgrad(z, weightedGrad));
    end

    function value = kktStationarity(z, dual, eg)
        el = M.lincomb(z, 1, eg, -1, problem.gegrad(z, dual));
        value = M.norm(z, M.egrad2rgrad(z, el));
    end

    function value = kkt(z, slack, dual, eg)
        value = qofree_kkt_value(kktStationarity(z,dual,eg),-slack,dual,[], ...
            qofree_manifold_violation(z,M.name()));
    end

    function out = stats(outer, inner)
        out = struct('iter', outer, 'inneriter', inner, 'subiter', totalInner, ...
            'cost', cost, 'KKTresidual', residual, 'time', toc(clock), ...
            'mu', mu, 'radius', radius, 'minslack', min(g), 'mindual', min(y), ...
            'accepted', naccepted, 'rejected', nrejected, ...
            'stoppingcriterion', '', 'multipliers', []);
    end
end

function [p, Hp, hitBoundary, timedOut] = truncatedCG(M, x, H, grad, radius, clock, maxtime)
% Steihaug tCG in the tangent space with the original forcing parameters.
p = M.zerovec(x);
Hp = p;
r = grad;
rr = M.inner(x, r, r);
r0 = sqrt(rr);
target = r0*min(r0, 0.1);
d = M.lincomb(x, -1, r);
hitBoundary = false;
timedOut = false;
model = 0;
for j = 1:M.dim()
    if rr <= 0, return; end
    if toc(clock) >= maxtime
        timedOut = true;
        return;
    end
    Hd = H(d);
    curvature = M.inner(x, d, Hd);
    pd = M.inner(x, p, d);
    dd = M.inner(x, d, d);
    room = max(0, radius^2-M.inner(x, p, p));
    if dd <= 0, return; end
    % Evaluate the positive root stably even when pd is large and positive.
    root = sqrt(max(0, pd^2+dd*room));
    if pd > 0
        boundaryStep = room/(root+pd);
    else
        boundaryStep = (root-pd)/dd;
    end
    if curvature <= 0 || rr/curvature >= boundaryStep
        p = M.lincomb(x, 1, p, boundaryStep, d);
        Hp = M.lincomb(x, 1, Hp, boundaryStep, Hd);
        hitBoundary = true;
        return;
    end
    alpha = rr/curvature;
    trial = M.lincomb(x, 1, p, alpha, d);
    Htrial = M.lincomb(x, 1, Hp, alpha, Hd);
    trialModel = M.inner(x, grad, trial)+0.5*M.inner(x, trial, Htrial);
    if ~(trialModel < model), return; end
    p = trial;
    Hp = Htrial;
    model = trialModel;
    r = M.lincomb(x, 1, r, alpha, Hd);
    rrNew = M.inner(x, r, r);
    if j >= 2 && sqrt(rrNew) <= target, return; end
    d = M.proj(x, M.lincomb(x, -1, r, rrNew/rr, d));
    rr = rrNew;
end
end
