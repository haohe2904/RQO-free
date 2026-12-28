function [problem, x0, y0] = rosenbrock_riptrm_problem()
% Appendix F benchmark on the same representatives as the Python release.
n = 5;
k = 3;
m = n*k;
alpha = 1e7;
lower = -0.01;
D = diff(eye(m),1,1);
diagTerm = [ones(m-1,1); 0];
H = 2*(alpha*(D'*D)+diag(diagTerm));
x0 = eye(n,k);
y0 = ones(m,1);
M = grassmannfactory(n,k);
% Use the single-matrix forms of the Manopt operations. This also works on
% MATLAB versions without pagewise matrix transpose and multiplication.
M.proj = @(x,u) u-x*(x'*u);
M.tangent = M.proj;
M.egrad2rgrad = M.proj;
M.ehess2rhess = @(x,eg,eh,p) M.proj(x,eh-p*(x'*eg));
M.transp = @(x,z,p) M.proj(z,p);
M.dist = @(x,z) norm(acos(min(1,svd(x'*z))));
M.randvec = @randomTangent;
problem.M = M;
problem.cost = @(x) (alpha*norm(D*rowvec(x))^2+norm(xAtStartOfPairs(x)-1)^2);
problem.egrad = @(x) unvec(H*rowvec(x)-2*diagTerm);
problem.ehess = @(x,p) unvec(H*rowvec(p));
problem.g = @(x) rowvec(x)-lower;
problem.dg = @(x,p) rowvec(p);
problem.gegrad = @(x,w) unvec(w);
problem.gehess = @(x,w,p) zeros(n,k);
problem.coordinates = @coordinates;
I = eye(m);
for j = 1:m
    w = I(:,j);
    E = -unvec(w);
    problem.ineq_constraint_cost{j,1} = @(x) lower-w'*rowvec(x);
    problem.ineq_constraint_grad{j,1} = @(x) E;
    problem.ineq_constraint_hess{j,1} = @(x,p) zeros(n,k);
end

    function p = randomTangent(x)
        p = M.proj(x,randn(n,k));
        p = p/norm(p,'fro');
    end
    function v = xAtStartOfPairs(x)
        v = rowvec(x);
        v = v(1:end-1);
    end
    function x = unvec(v)
        x = reshape(v,k,n)';
    end
    function [encode, decode] = coordinates(x)
        Z = null(x');
        cols = size(x,2);
        encode = @(p) reshape(Z'*p,[],1);
        decode = @(v) Z*reshape(v,[],cols);
    end
end

function v = rowvec(x)
v = reshape(x',[],1);
end
