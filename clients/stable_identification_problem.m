function [problem, x0, y0] = stable_identification_problem(label, regenerate, phaseOptions)
% Section 5 benchmark using the data shipped with the authors' Python code.
if nargin < 1, label = 'a'; end
if nargin < 2, regenerate = false; end
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root, 'benchmarks', 'StableIdentification');
n = readcsv('dim.csv');
table = readcsv('constset.csv');
past = zeros(n, 0);
next = zeros(n, 0);
h = 0.02;
for i = 1:5
    traj = readcsv(sprintf('noisyX_%d.csv', i));
    past = [past, traj(:,1:end-1)]; %#ok<AGROW>
    next = [next, traj(:,2:end)]; %#ok<AGROW>
end
N = size(past, 2);
gram = past*past';
I = eye(n);
[Jbasis, Sbasis] = factorBases(n);
objectiveHessA = (2*h^2/N)*kron(gram,I);

M = productmanifold(struct('J', skewsymmetricfactory(n), ...
    'R', sympositivedefinitefactory(n), 'Q', sympositivedefinitefactory(n)));
% The benchmark enforces these three factor geometries through M.retr.
% Give this particular manifold its own name for the legacy clients that
% use the generic "Product" name to detect their fixed-rank sphere factor.
M.name = @() 'Skew(n) x SPD(n) x SPD(n)';
% Pymanopt's skew component uses sqrt(intrinsic dimension) for typical_dist.
M.typicaldist = @() sqrt(M.dim());
problem.M = M;
problem.cost = @(z) norm((I+h*systemMatrix(z))*past-next, 'fro')^2/N;
problem.egrad = @objectiveGradient;
problem.ehess = @objectiveHessian;
problem.valid = @validPoint;
problem.validtangent = @finiteFactors;
problem.coordinates = @tangentCoordinates;
problem = addConstraints(problem, 1);
y0 = readcsv('initineqLagmult.csv');
if regenerate
    phaseDefaults = struct('maxAttempts',10,'maxOuterIter',4,'maxInnerIter',200, ...
        'maxtime',100,'tolKKTres',1e-2,'startingtolgradnorm',1e-3,'endingtolgradnorm',1e-6);
    if nargin < 3, phaseOptions = struct(); end
    phaseOptions = mergeOptions(phaseDefaults, phaseOptions);
    phase = addConstraints(problem, 0.95);
    for attempt = 1:phaseOptions.maxAttempts
        x0 = phaseOne(phase, M.rand(), y0, phaseOptions);
        if validPoint(x0) && all(problem.g(x0) > 0) && ...
                all(real(eig(systemMatrix(x0))) < 0)
            return;
        end
    end
    error('StableIdentification:PhaseI', ...
        'RALM Phase I did not produce an interior stable point in %d attempts.', phaseOptions.maxAttempts);
else
    if ~ischar(label) || numel(label) ~= 1 || ~any(label == 'abcdefghijklmnopqrst')
        error('Use a published initial-point label from a to t.');
    end
    x0.J = readcsv(['initJ_', label, '.csv']);
    x0.R = readcsv(['initR_', label, '.csv']);
    x0.Q = readcsv(['initQ_', label, '.csv']);
    if ~validPoint(x0) || any(problem.g(x0) <= 0)
        error('StableIdentification:InitialPoint', 'Published initial point failed the interior check.');
    end
end

    function values = readcsv(file)
        values = dlmread(fullfile(folder, file));
    end

    function q = addConstraints(q, scaling)
        rows = table(:,2)+1;
        cols = table(:,3)+1;
        ix = sub2ind([n,n], rows, cols);
        box = table(:,1) == 0 | table(:,1) == 1;
        if any(~box & table(:,1) ~= 2), error('Unknown constraint type.'); end
        % Preserve the Python order, including consecutive lower and upper
        % slacks for each box. Each g is slope*(A_ij-center) plus a quadratic.
        m = size(table,1)+nnz(box);
        indices = zeros(m,1);
        linear = zeros(m,1);
        quadratic = zeros(m,1);
        center = zeros(m,1);
        radius2 = zeros(m,1);
        k = 0;
        for j = 1:numel(ix)
            k = k+1;
            if box(j)
                range = k:k+1;
                indices(range) = ix(j);
                linear(range) = [1;-1];
                center(range) = scaling*table(j,4:5)';
                k = k+1;
            else
                indices(k) = ix(j);
                quadratic(k) = 1;
                center(k) = table(j,4);
                radius2(k) = ((2-scaling)*table(j,5))^2;
            end
        end
        q.g = @g;
        q.dg = @dg;
        q.valueDifferences = @valueDifferences;
        q.gegrad = @gegrad;
        q.gehess = @gehess;
        q.qoMatrices = @qoMatrices;
        q.qoGaussNewton = @(z) qoMatrices(z, [], true);
        % A single curve increases each entry of A while fixing Q. At a
        % zero slope the quadratic g increases, so c=-g stays inactive.
        q.almssnTieActive = @(z) slopes(systemMatrix(z)) < 0;
        unit = eye(m);
        for k = 1:m
            select = unit(:,k);
            q.ineq_constraint_cost{k,1} = @(z) -select'*g(z);
            q.ineq_constraint_grad{k,1} = @(z) gegrad(z,-select);
            q.ineq_constraint_hess{k,1} = @(z,p) gehess(z,-select,p);
        end

        function val = g(z)
            A = systemMatrix(z);
            offset = A(indices)-center;
            val = linear.*offset+quadratic.*offset.^2-radius2;
        end
        function [df,dg] = valueDifferences(x, trial)
            % Compute finite differences algebraically, avoiding subtraction
            % of two independently rounded objective/constraint values.
            A = systemMatrix(x);
            E = (I+h*A)*past-next;
            dA = ((trial.J-x.J)-(trial.R-x.R))*trial.Q ...
                + (x.J-x.R)*(trial.Q-x.Q);
            dE = h*dA*past;
            df = sum(dE(:).*(2*E(:)+dE(:)))/N;
            entries = dA(indices);
            dg = (slopes(A)+quadratic.*entries).*entries;
        end
        function val = dg(z, p)
            A = systemMatrix(z);
            dA = systemDerivative(z, p);
            val = slopes(A).*dA(indices);
        end
        function val = gegrad(z, w)
            val = pullbackGradient(z, matrixWeights(slopes(systemMatrix(z)).*w));
        end
        function val = gehess(z, w, p)
            A = systemMatrix(z);
            dA = systemDerivative(z, p);
            G = matrixWeights(slopes(A).*w);
            H = matrixWeights(2*quadratic.*w.*dA(indices));
            val = pullbackHessian(z, p, G, H);
        end
        function [H, G, gaussNewton] = qoMatrices(z, y, gaussNewtonOnly)
            % Columns follow the orthonormal (J, R, Q) coordinates of decode.
            Rchol = chol(z.R,'lower');
            Qchol = chol(z.Q,'lower');
            Rbasis = kron(Rchol,Rchol)*Sbasis;
            Qbasis = kron(Qchol,Qchol)*Sbasis;
            JRbasis = [Jbasis, -Rbasis];

            % Jacobian of A=(J-R)*Q and gradient columns of c=-g.
            A = systemMatrix(z);
            slope = slopes(A);
            jacobianA = [kron(z.Q',I)*JRbasis, kron(I,z.J-z.R)*Qbasis];
            G = -(slope.*jacobianA(indices,:))';

            % Least-squares curvature in the tangent coordinates.
            objectiveAction = objectiveHessA*jacobianA;
            if nargin > 2 && gaussNewtonOnly
                H = jacobianA'*objectiveAction;
                return;
            end
            if nargout > 2
                gaussNewton = jacobianA'*objectiveAction;
            end

            % Curvature of the Lagrangian as a function of A.
            constraintCurvature = matrixWeights(2*quadratic.*y);
            lagrangianGradientA = objectiveMatrixGradient(z)-matrixWeights(slope.*y);
            H = jacobianA'*(objectiveAction-constraintCurvature(:).*jacobianA);

            % Mixed derivative of A links the (J,R) block to the Q block.
            jrBlock = 1:size(JRbasis,2);
            qBlock = size(JRbasis,2)+(1:size(Qbasis,2));
            coupling = JRbasis'*kron(I,lagrangianGradientA)*Qbasis;
            H(jrBlock,qBlock) = H(jrBlock,qBlock)+coupling;
            H(qBlock,jrBlock) = H(qBlock,jrBlock)+coupling';

            % Connection terms in the two affine-invariant SPD factors.
            rBlock = size(Jbasis,2)+(1:size(Rbasis,2));
            gradR = Rchol'*(-lagrangianGradientA*z.Q')*Rchol;
            gradQ = Qchol'*((z.J-z.R)'*lagrangianGradientA)*Qchol;
            H(rBlock,rBlock) = H(rBlock,rBlock)+spdCurvature(gradR);
            H(qBlock,qBlock) = H(qBlock,qBlock)+spdCurvature(gradQ);
        end
        function H = spdCurvature(W)
            W = (W+W')/2;
            H = (Sbasis'*(kron(I,W)+kron(W,I))*Sbasis)/2;
        end
        function v = slopes(A)
            v = linear+2*quadratic.*(A(indices)-center);
        end
        function W = matrixWeights(weights)
            % Multiple inequalities can refer to the same entry.
            W = reshape(accumarray(indices, weights, [n*n,1]), n, n);
        end
    end

    function e = objectiveGradient(z)
        W = objectiveMatrixGradient(z);
        e = pullbackGradient(z, W);
    end

    function e = objectiveHessian(z, p)
        W = objectiveMatrixGradient(z);
        H = (2*h^2/N)*systemDerivative(z, p)*gram;
        e = pullbackHessian(z, p, W, H);
    end

    function W = objectiveMatrixGradient(z)
        E = (I+h*systemMatrix(z))*past-next;
        W = (2*h/N)*(E*past');
    end
end

function x = phaseOne(problem, x, y, options)
% Feasibility-only RALM from the authors' generator, with steepest descent.
M = problem.M;
rho = 1;
oldViolation = Inf;
clock = tic;
decay = (options.endingtolgradnorm/options.startingtolgradnorm)^(1/30);
for outer = 1:options.maxOuterIter
    remaining = options.maxtime-toc(clock);
    if remaining <= 0, break; end
    normalizedDual = y/rho;
    penalty = @(z) max(0, normalizedDual-problem.g(z));
    subproblem.M = M;
    subproblem.cost = @(z) (rho/2)*norm(penalty(z))^2;
    % The ambient vector is a struct, so scale it with M.lincomb.
    subproblem.grad = @(z) M.egrad2rgrad(z, ...
        M.lincomb(z, -rho, problem.gegrad(z, penalty(z))));
    opts = struct('verbosity', 0, 'maxiter', options.maxInnerIter, 'maxtime', remaining, ...
        'minstepsize', 1e-10, 'tolgradnorm', max(options.endingtolgradnorm, options.startingtolgradnorm*decay^(outer-1)));
    x = steepestdescent(subproblem, x, opts);
    g = problem.g(x);
    violation = norm(max(-normalizedDual, -g), inf);
    y = min(20, max(0, y-rho*g));
    if violation > 0.8*oldViolation, rho = rho/0.3; end
    oldViolation = violation;
    stationarity = M.norm(x, M.egrad2rgrad(x, problem.gegrad(x,y)));
    if norm([stationarity; min(g,0); y.*g]) <= options.tolKKTres, break; end
end
end

function [Jbasis, Sbasis] = factorBases(n)
% Vectorized Frobenius-orthonormal bases in upper-triangular order.
[i,j] = find(triu(true(n),1));
idx = sub2ind([n,n],i,j);
rev = sub2ind([n,n],j,i);
Jbasis = zeros(n*n,numel(idx));
Jbasis(sub2ind(size(Jbasis),idx,(1:numel(idx))')) = 1/sqrt(2);
Jbasis(sub2ind(size(Jbasis),rev,(1:numel(idx))')) = -1/sqrt(2);

[i,j] = find(triu(true(n)));
idx = sub2ind([n,n],i,j);
rev = sub2ind([n,n],j,i);
scale = 1./sqrt(1+(i~=j));
Sbasis = zeros(n*n,numel(idx));
col = (1:numel(idx))';
Sbasis(sub2ind(size(Sbasis),idx,col)) = scale;
Sbasis(sub2ind(size(Sbasis),rev,col)) = scale;
end

function [encode, decode] = tangentCoordinates(x)
% Frobenius coordinates for Skew; Cholesky whitening for the SPD metric.
n = size(x.J,1);
strict = find(triu(true(n),1));
upper = find(triu(true(n)));
weight = sqrt(1+(mod(upper-1,n)+1 ~= ceil(upper/n)));
nj = numel(strict);
ns = numel(upper);
r = chol(x.R,'lower');
q = chol(x.Q,'lower');
encode = @toCoordinates;
decode = @fromCoordinates;

    function v = toCoordinates(u)
        R = r\u.R/r';
        Q = q\u.Q/q';
        v = [sqrt(2)*u.J(strict); weight.*R(upper); weight.*Q(upper)];
    end

    function u = fromCoordinates(v)
        J = zeros(n);
        J(strict) = v(1:nj)/sqrt(2);
        u.J = J-J';
        u.R = r*symmetric(v(nj+(1:ns)))*r';
        u.Q = q*symmetric(v(nj+ns+(1:ns)))*q';
    end

    function S = symmetric(v)
        S = zeros(n);
        S(upper) = v./weight;
        S = S+triu(S,1)';
    end
end

function tf = validPoint(z)
tf = finiteFactors(z);
if tf
    [~, rflag] = chol(z.R);
    [~, qflag] = chol(z.Q);
    tf = rflag == 0 && qflag == 0;
end
end

function tf = finiteFactors(z)
tf = all(isfinite(z.J(:))) && all(isfinite(z.R(:))) && all(isfinite(z.Q(:)));
end

function A = systemMatrix(z)
A = (z.J-z.R)*z.Q;
end

function dA = systemDerivative(z, p)
dA = (p.J-p.R)*z.Q+(z.J-z.R)*p.Q;
end

function e = pullbackGradient(z, W)
J = W*z.Q';
e = struct('J', J, 'R', -J, 'Q', (z.J-z.R)'*W);
end

function e = pullbackHessian(z, p, W, H)
J = H*z.Q'+W*p.Q';
e = struct('J', J, 'R', -J, 'Q', (p.J-p.R)'*W+(z.J-z.R)'*H);
end
