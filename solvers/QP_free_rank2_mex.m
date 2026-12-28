function [xfinal, costfinal, residual,stopreason,diagnostics] = QP_free_rank2_mex(m, n, k, P, A, eqindices, ineqindices, x0, options)

    if isfield(options,'tolKKTres');             tol                  = options.tolKKTres;              end
    if isfield(options,'verbosity');             printyes             = options.verbosity;              end
    if isfield(options,'maxiter');               maxiter              = options.maxiter;                end
    if isfield(options,'mineigval_correction');  mineigval_correction = options.mineigval_correction;   end
    
    gaussNewtonThreshold = Inf;
    if isfield(options, 'qo_gauss_newton_threshold')
        gaussNewtonThreshold = options.qo_gauss_newton_threshold;
    end
    maxtime = Inf;
    if isfield(options, 'maxtime'), maxtime = options.maxtime; end

    %% Initialization
    Time = tic;
    stopreason = 0;
    lineSearchFailed = false;
    mk = m*k;
    x = x0; dS = diag(x.S); 
    x.invS = 1./dS;
    X = x.U*(x.V'.*dS);  % compute x.U*x.S*x,V';
    recordHistory = nargout > 4 && isfield(options,'record_iteration_history') ...
        && options.record_iteration_history;
    if recordHistory
        Xhistory = zeros(m,n,maxiter+1);
        KKThistory = nan(maxiter+1,1);
    end
    recordDomain = nargout > 4 && isfield(options,'record_retraction_domain') ...
        && options.record_retraction_domain;
    if recordDomain
        % Entries correspond to the correction full step, the arc-search
        % unit step, and the reduced arc-search steps, respectively.
        domain = struct('counts',zeros(1,3),'minGap',inf(1,3), ...
            'violations',zeros(1,3),'minIterateSingularValue',dS(end), ...
            'maxIterateFrobeniusNorm',norm(X,'fro'),'acceptedSteps',0);
    end
    
    % Papameters setting
    nu = 2.3; tau = 0.8; varrho = 2.4; kappa = 0.55;
    sigma = 0.4; varsigma = 0.5; gamma_max = 50;
    % Let the sensitivity demo override one parameter at a time.
    if isfield(options, 'nu'), nu = options.nu; end
    if isfield(options, 'sigma'), sigma = options.sigma; end
    if isfield(options, 'tau'), tau = options.tau; end
    rho = 2; rho_u = 1.5; c1 = 0.5; c2 = 0.5; c3 = 0.5;
    cor_tol = 1e-5; ls_max_steps = 50;
    
    % Problem informations
    dim = (m+n-k)*k;
    ineq_num = length(ineqindices); eq_num = length(eqindices);
    constraint_number = ineq_num + eq_num;
    dimsystem = dim + constraint_number;
    
    % Initial Lagrange multiplier vectors and gammas
    mus = ones(ineq_num, 1); 
    lambdas = ones(eq_num, 1);
    gammas = 0.1*ones(constraint_number, 1);
    
    % Store cx which is the constriant function values
    cx = zeros(constraint_number,1);
    
    %% Make alpha and beta and delta
    for i = 1:constraint_number
        if i <= ineq_num
            cx(i) = -X(ineqindices(i));
        else 
            cx(i) = X(eqindices(i-ineq_num)) - A(eqindices(i-ineq_num));
        end
    end
    
    ineqindices = ineqindices(:);
    eqindices = eqindices(:);
    [entryRows,entryCols] = ind2sub([m,n],[ineqindices;eqindices]);
    [obsRows,obsCols,obsWeights] = find(P);

    % Compute objective value
    PXA = P.*(X-A);
    xcost = 0.5*norm(PXA, 'fro')^2;
    
    % Update penalty parameter flag
    rho_flag = 0;


    %%
    zerosV = zeros(n,n-k);
    zerosU = zeros(m,m-k);


   % base = cell(dim,1);

    %M = fixedrankembeddedfactory(m, n, k); % m: # of rows, n: # of cols, k: rank
    
    for iter = 0:maxiter
        

        % x.Upe = null(x.U'); x.Vpe = null(x.V');
        % for i = 1:k^2
        %     [row, col] = ind2sub([k,k], i);
        %     base{i} = x.U(:,row)*x.V(:,col)';
        %     base{i} = x.U(:,row)*x.Vpe(:,col)';
        %     base{i} = x.Upe(:,row)*x.V(:,col)';
        % end
        % 
        % for i = 1:mk-k^2
        %     %[d1,d2] = size(x.Upe)
        %     [row, col] = ind2sub([m-k,k], i);
        %     base{i+k^2} = x.Upe(:,row)*x.V(:,col)';
        % end
        % 
        % for i = 1:n*k-k^2
        %     [row, col] = ind2sub([k,n-k], i);
        %     base{i+mk} = x.U(:,row)*x.Vpe(:,col)';
        % end
        
        %% Check whether the iteration point information needs to be updated
        if rho_flag == 0
            [alpha,beta,delta] = qo_rank_smoothing(cx,gammas);
       
            % Compute v,s at Q by Algorithm 3 in Huang et al (2017), where Q is Orthogonal matrix.
            [qr_V, tau_V] = dgeqrf_mex([x.V, zerosV]);
            [qr_U, tau_U] = dgeqrf_mex([x.U, zerosU]);

            %[vU, sU] = fun_vs(x.U, m, k);
            %[vV, sV] = fun_vs(x.V, n, k);
        
            Uperp = apply_q_mex([zeros(k,m-k); eye(m-k)],qr_U,tau_U,'N');
            Vperp = apply_q_mex([zeros(k,n-k); eye(n-k)],qr_V,tau_V,'N');
            Gradc = qo_rank_entry_gradients(x.U,x.V,Uperp,Vperp,entryRows,entryCols);
            Gradc(:,1:ineq_num) = -Gradc(:,1:ineq_num);
            Eqgrads = Gradc(:,ineq_num+1:end);
            betaDiagonal = -sqrt(2).*beta;

            %% Compute Euclidean and Riemannian gradient (in vector representation) of Lagrangian function
            egradf = PXA;
            gradf = Proj_fixrank_mex(egradf, x, qr_U, tau_U, qr_V, tau_V, m, n, k);
            vgradf = [gradf.A(:); gradf.C(:); gradf.B(:)];
            egradLag = gradLagrangian(egradf, mus, lambdas, ineqindices, eqindices, ineq_num, eq_num, m, n);
            gradLag = Proj_fixrank_mex(egradLag, x, qr_U, tau_U, qr_V, tau_V, m, n, k);
            vgradLag = [gradLag.A(:); gradLag.C(:); gradLag.B(:)];

            % ABC = [gradLag.A gradLag.B'; gradLag.C zeros(m-k,n-k)];
            % 
            % G22 = fun_beta(ABC, vU, sU, m, k);
            % G2 = fun_beta(G22', vV, sV, n, k);
            % G2 = G2'
            % 
            % G1 = M.egrad2rgrad(x, egradLag)


            % main_e_dir = vgradLag;
            % Sdot_main = reshape(main_e_dir(1:k^2), [k,k]); 
            % K_main = reshape(main_e_dir(k^2+1:mk), [m-k,k]);
            % W_mian = reshape(main_e_dir(mk+1:end), [n-k,k]);
            % 
            % main_dir.S = Sdot_main;
            % if m <= n
            %     M1_main = fun_beta([Sdot_main; K_main], vU, sU, m, k);
            %     M2_mian = fun_beta([zeros(k); W_mian], vV, sV, n, k);
            %     main_dir.Up = M1_main - x.U*Sdot_main;
            %     main_dir.Vp = M2_mian;
            % else
            %     M1_main = fun_beta([zeros(k); K_main], vU, sU, m, k);
            %     M2_mian = fun_beta([Sdot_main'; W_mian], vV, sV, n, k);
            %     main_dir.Up = M1_main;
            %     main_dir.Vp = M2_mian - x.V*Sdot_main';
            % end
            % G1 = x.U*main_dir.S*x.V'+main_dir.Up*x.V'+x.U*main_dir.Vp'
        end
    
        gradLagnorm = norm(vgradLag, 2);
    
        % Compute KKT residual and check the stopping conditions
        KKT_res = qofree_kkt_value(gradLagnorm, -X(ineqindices), mus, X(eqindices)-A(eqindices), ...
            qofree_manifold_violation(x,'rank'));
        if isfield(options,'rubRecord'), options.rubRecord(KKT_res); end
    
        if recordHistory
            Xhistory(:,:,iter+1) = X;
            KKThistory(iter+1) = KKT_res;
        end
        ttime = toc(Time);
        done = KKT_res <= tol || iter >= maxiter || ttime >= maxtime;
        nextDecade = floor(log10(KKT_res));
        if iter == 0, printedDecade = Inf; end
        if iter > 0 && (printyes == 2 || (printyes >= 3 && (iter == 1 || nextDecade < printedDecade || done)) ...
                || (printyes == 1 && (iter == 1 || done || mod(iter,100) == 0)))
            fprintf('Iter: %d, Cost: %f, KKT residual: %.4e, Time: %.4e\n', ...
                iter, xcost, KKT_res, ttime);
            printedDecade = min(printedDecade,nextDecade);
        end
        if done
            stopreason = double(KKT_res <= tol);
            break;
        end

        % A penalty-only update changes the right-hand sides, not this factor.
        if rho_flag == 0
            useGaussNewton = KKT_res > gaussNewtonThreshold;
            lagGradient = egradLag;
            if useGaussNewton, lagGradient = []; end
            HL = qo_rank_hessian(x,Uperp,Vperp,lagGradient,obsRows,obsCols,obsWeights);
            HL = qo_regularize_hessian(HL,mineigval_correction,useGaussNewton);
            solveDirection = qo_direction_solver(HL,Gradc,alpha,betaDiagonal);
        end

        % Make the vector expression of gradpen
        vgradpen = vgradf - rho*sum(Eqgrads,2);

        % gradeqc = zeros(m,n);
        % gradeqc(eqindices) = 1;
        % gradpen = egradf - rho*gradeqc;
        % vgradpen = zeros(dim,1);
        % for l = 1:dim
        %     vgradpen(l)=base{l}(:)'*gradpen(:);
        % end
    

        % Solve the first linear system.
        b1 = [-vgradpen; zeros(constraint_number,1)];
        dir_multipliers1 = solveDirection(b1); 
        dir1 = dir_multipliers1(1:dim);
        multipliers1 = dir_multipliers1(dim+1:dimsystem);
        m_ineq1 = multipliers1(1:ineq_num);
        m_eq1 = multipliers1(ineq_num+1:end);
    
        min_ineq1 = min(m_ineq1); min_eq1 = min(m_eq1); 
        dir1_norm = norm(dir1,2);
    
        % Update rho, a penalty parameter, if necessary.
        if  dir1_norm <= c1 && min_eq1 < c2 && min_eq1 >= -c3 && min_ineq1 >= -c3
            rho = rho_u*rho;
            % The iterate and original KKT multipliers have not changed.
            rho_flag = 1;
            continue
        else
            rho_flag = 0;
        end
        
        % Solve the second linear system.
        al_lam3 = alpha.*(min(multipliers1,0).^3);
        b2 = [-vgradpen; al_lam3];
        dir_multipliers2 = solveDirection(b2); 
        dir2 = dir_multipliers2(1:dim);
        multipliers2 = dir_multipliers2(dim+1:dimsystem);
        dir2_norm_nu = norm(dir2,2)^nu;
    
        % If the norm of direction2 is too smaller, then we don't need to 
        % solve the thrid linear system. And using the direction2 as a master
        % search direction.
        if dir2_norm_nu > 1e-16
    
            % Solve the thrid linear system.
            b3 = [-vgradpen; al_lam3-dir2_norm_nu*alpha];
            dir_multipliers3 = solveDirection(b3);
            dir3 = dir_multipliers3(1:dim);
            multipliers3 = dir_multipliers3(dim+1:dimsystem);
    
            % Computing the main line serach direction.
            vgptd2 = vgradpen'*dir2; vgptd3 = vgradpen'*dir3;
            if vgptd3 <= tau*vgptd2
                theta = 1;
            else
                theta = (1-tau)*vgptd2/(vgptd2-vgptd3);
            end
            main_e_dir = (1-theta)*dir2 + theta*dir3;
            multipliers = (1-theta)*multipliers2 + theta*multipliers3;
         else
            main_e_dir = dir2;
            multipliers = multipliers2;
        end

        %main_e_dir 
    
        %% Converting the main direction to the tangent space at current iteration point by Algorithm 7 in Huang et al (2017).
        main_dir_norm = norm(main_e_dir,2);
        Sdot_main = reshape(main_e_dir(1:k^2), [k,k]); 
        K_main = reshape(main_e_dir(k^2+1:mk), [m-k,k]);
        W_mian = reshape(main_e_dir(mk+1:end), [n-k,k]);

        main_dir.S = Sdot_main;

        M1_main = apply_q_mex([zeros(k); K_main],qr_U, tau_U, 'N'); 
        M2_main = apply_q_mex([zeros(k); W_mian],qr_V, tau_V, 'N'); 
        main_dir.Up = M1_main;
        main_dir.Vp = M2_main;

        %VV = x.U*main_dir.S*x.V'+main_dir.Up*x.V'+x.U*(main_dir.Vp)'

        % Sdot_main
        % M1_main
        
        % G1 = x.U*main_dir.S*x.V' + x.U*main_dir.Vp' + main_dir.Up*x.V';
        % G1 = M.egrad2rgrad(x, G1)
        %
        % G1 = zeros(m,n);
        % for l = 1:dim
        %     G1 = G1 + main_e_dir(l)*base{l};
        % end
        % main_dir.S = x.U'*G1*x.V;
        % main_dir.Up = x.Upe*x.Upe'*G1*x.V;
        % main_dir.Vp = x.Vpe*x.Vpe'*G1'*x.U;
                
         %% Computing the correction direction if current point sufficiently close an KKT point.
        if KKT_res < cor_tol
            active_index = (cx+multipliers >= 0);
            active_Gradc = Gradc(:, active_index);
            al_dl_lam = abs(alpha./(sqrt(2)*delta.*multipliers)-1);
            omega = max(main_dir_norm^varrho,max([0;al_dl_lam(active_index)])^kappa*main_dir_norm^2);
            
            % % Security guarantee for algorithm.
            % if omega == inf
            %     omega = main_dir_norm^varrho;
            % end
             
            % Compute newx_cor and c_i(newx_cor) for i \in active set
            newx_cor = retr(x, main_dir, k, 1); % retraction
            newX_cor = newx_cor.U*(newx_cor.V'.*diag(newx_cor.S));
            
            active_newx_cor = zeros(nnz(active_index),1); 
            i_act = 1;
            for i = 1:constraint_number
                if i <= ineq_num && active_index(i)
                    active_newx_cor(i_act) = -newX_cor(ineqindices(i));
                    i_act = i_act + 1;
                elseif i > ineq_num && active_index(i)
                    active_newx_cor(i_act) = newX_cor(eqindices(i-ineq_num)) - A(eqindices(i-ineq_num));
                    i_act = i_act + 1;
                end
            end
            
            coeff = qo_second_order_correction(HL,active_Gradc',-active_newx_cor-omega);
            
            % Computing the correction direction on tanget space
            if numel(coeff) == dim && all(isfinite(coeff)) && norm(coeff,2) <= main_dir_norm
                Sdot_cor = reshape(coeff(1:k^2), [k,k]); 
                K_cor = reshape(coeff(k^2+1:mk), [m-k,k]);
                W_cor = reshape(coeff(mk+1:end), [n-k,k]);
        
                cor_dir.S = Sdot_cor;

                M1_cor = apply_q_mex([zeros(k); K_cor],qr_U, tau_U, 'N');
                M2_cor = apply_q_mex([zeros(k); W_cor], qr_V, tau_V,'N'); 
                cor_dir.Up = M1_cor;
                cor_dir.Vp = M2_cor;
               
            else
                cor_dir.S = 0; cor_dir.Up = 0; cor_dir.Vp = 0;
            end
        end
    
        %% curvilinear search
        t = 1; ls = 1; 
        descent = sigma*t*(main_e_dir'*vgradpen);
        
        while ls <= ls_max_steps
            if KKT_res < cor_tol
                Dir.S = t*main_dir.S + t^2*cor_dir.S;
                Dir.Up = t*main_dir.Up + t^2*cor_dir.Up;
                Dir.Vp = t*main_dir.Vp + t^2*cor_dir.Vp;
            else
                Dir.S = t*main_dir.S;
                Dir.Up = t*main_dir.Up;
                Dir.Vp = t*main_dir.Vp;
                %Dir.M = Dir.S;
                %a11 = Dir.S
            end
            newx = retr(x, Dir, k, 2 + (ls > 1));
            newX = newx.U*(newx.V'.*diag(newx.S));
            ls_cx = [-newX(ineqindices); newX(eqindices)-A(eqindices)];
            trialSingularValues = diag(newx.S);
            fullRank = all(trialSingularValues > max(m,n)*eps(trialSingularValues(1)));
            if fullRank && all(isfinite(ls_cx) & ls_cx < 0)
                % Expand the squared loss difference before the Armijo test.
                step = newX-X;
                observedStep = P.*step;
                change = PXA(:)'*observedStep(:)+0.5*(observedStep(:)'*observedStep(:)) ...
                    -rho*sum(step(eqindices));
                if isfinite(change) && change <= descent
                    PnewXA = P.*(newX-A);
                    newxcost = 0.5*norm(PnewXA,'fro')^2;
                    break;
                end
            end
            t = varsigma*t;
            descent = varsigma*descent;
            ls = ls+1;
        end
        if ls > ls_max_steps
            lineSearchFailed = true;
            if printyes > 0
                fprintf('QP_free stop: no feasible Armijo step at iteration %d (KKT %.4e).\n', ...
                    iter,KKT_res);
            end
            break;
        end

        % Update variables to new iterate
        x = newx; X = newX; cx = ls_cx;
        dS = diag(x.S); x.invS = 1./dS;
        if recordDomain
            domain.minIterateSingularValue = min(domain.minIterateSingularValue,dS(end));
            domain.maxIterateFrobeniusNorm = max(domain.maxIterateFrobeniusNorm,norm(X,'fro'));
            domain.acceptedSteps = domain.acceptedSteps + 1;
        end
        PXA = PnewXA; xcost = newxcost;

        % Update gammas, mus and lambdas
        gammas = min(max(max(multipliers1,main_dir_norm),sqrt(realmin)),gamma_max);
        mus = m_ineq1; lambdas = m_eq1 - rho; 

    end
    xfinal = x; costfinal = xcost; residual = KKT_res;
    if nargout > 4
        diagnostics = struct('iterations',iter,'lineSearchFailed',lineSearchFailed);
        if recordDomain
            diagnostics.retractionDomain = domain;
        end
        if recordHistory
            diagnostics.history = struct('X',Xhistory(:,:,1:iter+1), ...
                'KKT',KKThistory(1:iter+1));
            diagnostics.inequalityMultipliers = mus;
            diagnostics.equalityMultipliers = lambdas;
        end
    end
    
      
    %% Support functions
    function egradLag = gradLagrangian(gf, mus, lambdas, ineqindices, eqindices, ineq_num, eq_num, m, n)
        Lams = zeros(m,n); Mus = zeros(m,n);
        for numeq = 1:eq_num
            keq = eqindices(numeq);
            Lams(keq) = lambdas(numeq);
        end
        for numineq = 1:ineq_num
            kineq = ineqindices(numineq);
            Mus(kineq) = -mus(numineq);
        end
        egradLag = gf + Lams + Mus;
    end
    
    % Calculating the KKT residual at (X, mus, Xgradnorm, eqindices, ineqindices)
    function Y = retr(x, Z, p, kind)

        [Qu, Ru] = qr([x.U, Z.Up], 0);
        [Qv, Rv] = qr([x.V, Z.Vp], 0);

        [U1, S1, V1] = svd(Ru*[x.S + Z.S, eye(p); eye(p), zeros(p)]*Rv');
        if recordDomain
            % The QR factors have orthonormal columns, so this small SVD
            % contains the singular values of the untruncated trial matrix.
            singularValues = diag(S1);
            gap = singularValues(p)-singularValues(p+1);
            domain.counts(kind) = domain.counts(kind) + 1;
            if isfinite(gap)
                domain.minGap(kind) = min(domain.minGap(kind),gap);
            end
            domain.violations(kind) = domain.violations(kind) + ~(isfinite(gap) && gap > 0);
        end
    
        Y.U = Qu*U1(:, 1:p); 
        Y.V = Qv*V1(:, 1:p); 
        Y.S = S1(1:p, 1:p);
    end
end
