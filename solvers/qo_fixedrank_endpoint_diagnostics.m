function info = qo_fixedrank_endpoint_diagnostics(x,A,P,eqindices,ineqindices,mu,lambda,activityTolerance)
% Analyze the original Lagrangian at a fixed-rank numerical endpoint.
% mu multiplies -X(ineqindices), lambda multiplies X(eqindices)-A(eqindices).
X = x.U*x.S*x.V';
Uperp = null(x.U');
Vperp = null(x.V');
r = size(x.S,1);
x.invS = 1./diag(x.S);

slacks = X(ineqindices);
active = slacks <= activityTolerance;
activeIndices = ineqindices(active);
[activeRows,activeCols] = ind2sub(size(X),activeIndices);
[eqRows,eqCols] = ind2sub(size(X),eqindices);
[obsRows,obsCols,weights] = find(P);
Jineq = -qo_rank_entry_gradients(x.U,x.V,Uperp,Vperp,activeRows,activeCols)';
Jeq = qo_rank_entry_gradients(x.U,x.V,Uperp,Vperp,eqRows,eqCols)';
Jobs = qo_rank_entry_gradients(x.U,x.V,Uperp,Vperp,obsRows,obsCols)';
Jactive = [Jeq; Jineq];
[~,S,V] = svd(Jactive);
constraintSingularValues = diag(S);
licqTolerance = max(size(Jactive))*eps(max([1;constraintSingularValues]));
licqRank = nnz(constraintSingularValues > licqTolerance);
W = V(:,licqRank+1:end);

% The objective in this experiment is ||P.*(X-A)||_F^2/2 with a binary mask.
fit = P.*(X-A);
ambientLagGradient = fit;
ambientLagGradient(eqindices) = ambientLagGradient(eqindices)+lambda;
ambientLagGradient(ineqindices) = ambientLagGradient(ineqindices)-mu;
H = qo_rank_hessian(x,Uperp,Vperp,ambientLagGradient,obsRows,obsCols,weights);
Hred = W'*H*W;
Hred = (Hred+Hred')/2;
spectrum = sort(eig(Hred));
eigenTolerance = 1e-10*max([1;abs(spectrum)]);

info = struct('fitNorm',norm(fit,'fro'), ...
    'equalityResidual',norm(X(eqindices)-A(eqindices)), ...
    'minInequalitySlack',min(slacks),'numInequalities',numel(slacks), ...
    'activeRows',activeRows,'activeCols',activeCols,'activityTolerance',activityTolerance, ...
    'inequalityMultiplierNorm',norm(mu),'equalityMultiplierNorm',norm(lambda), ...
    'gradLagNorm',norm([reshape(x.U'*ambientLagGradient*x.V,[],1); ...
                       reshape(Uperp'*ambientLagGradient*x.V,[],1); ...
                       reshape(Vperp'*ambientLagGradient'*x.U,[],1)]), ...
    'strictlyComplementary',all(mu(active) > activityTolerance), ...
    'tangentDimension',r*(sum(size(X))-r),'numObjectiveEntries',numel(weights), ...
    'numEqualities',numel(eqindices),'licqRank',licqRank,'licqRows',size(Jactive,1), ...
    'licqTolerance',licqTolerance,'minActiveJacobianSingularValue',min(constraintSingularValues), ...
    'observationEqualityNullity',size(Jobs,2)-rank([Jobs;Jeq]), ...
    'reducedHessian',Hred,'reducedSpectrum',spectrum,'eigenTolerance',eigenTolerance, ...
    'numPositive',nnz(spectrum > eigenTolerance),'numNegative',nnz(spectrum < -eigenTolerance), ...
    'numNearZero',nnz(abs(spectrum) <= eigenTolerance));
end
