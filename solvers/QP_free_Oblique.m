function [xfinal, costfinal, residual, stopreason] = QP_free_Oblique(d, s, A, C, X0, options)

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
    X = X0; I_d = eye(d);

   % M = obliquefactory(d,s);
    
    % Algoritmh papameters setting
    nu = 2.3; tau = 0.8; varrho = 2.4; kappa = 0.55;
    sigma = 0.4; varsigma = 0.5; gamma_max = 50;
    cor_tol = 1e-5; ls_max_steps = 5;
    
    % Problem informations
    dim = (d-1)*s; ineq_num = d*s; d_1 = d - 1;
    constraint_number = ineq_num;
    dimsystem = dim + constraint_number;
    Upsilon = 0.5;
    costFactor = [];
    if size(A,2) < d-1 && isequal(C,-A*A')
        costFactor = A;
    end
    if gaussNewtonThreshold < Inf
        % Adding norm(A,2)^2*||X||_F^2 adds a constant on the manifold.
        gaussNewtonShift = 2*norm(A,2)^2;
    end
    
    % Initial Lagrange multiplier vectors and gammas
    mus = zeros(ineq_num, 1); 
    gammas = 1e-1*ones(constraint_number, 1);
    %gammas = mus;
    
    % Store cx which is the constriant function values
    cx = zeros(constraint_number,1);
    ls_cx = zeros(constraint_number,1);
    
    %% Make cx
    for i = 1:constraint_number
      cx(i) = -X(i);
    end
    
    % Compute objective value
    XtA = X'*A; sX = sum(X,2);
    Xcost = -norm(XtA, 'fro')^2 + Upsilon*(norm(sX,2)^2/s-1);
    
    % Update line search parameter flag
    ls_tag = 0;
    
    %% Main loop
    for iter = 0:maxiter
        
        cx_gam = (cx.^2+gammas.^2).^0.5;
        alpha = cx./cx_gam + 1;
        beta = (1-gammas./cx_gam).^0.5;
        % delta = -beta./cx;
        delta = (1./(cx_gam.*(gammas+cx_gam))).^.5;
   
        % Compute v,s at Q by Algorithm 3 in Huang et al (2017), where Q is Orthogonal matrix.
        [Ob_v, ~] = Ob_fun_vs(X, d, s);
    
        tangentBasis = zeros(d,dim);
        for j = 1:s
            block = (j-1)*d_1+(1:d_1);
            tangentBasis(:,block) = I_d(:,2:end) - 2*Ob_v(:,j)*Ob_v(2:end,j)';
        end
        Gradc = qo_oblique_gradients(tangentBasis,d,s);
        betaDiagonal = -sqrt(2).*beta;

        %% Compute Euclidean and Riemannian gradient (in vector representation) of Lagrangian function
        CX = -A*XtA';
        egradf = 2*CX + (2*Upsilon/s)*(sX*ones(1,s));
        %egradf = egradf(:); vx = X(:);
        gradf = egradf - sum(egradf.*X,1).*X;
        vgradm = gradf - 2*sum(gradf.*Ob_v,1).*Ob_v;
        vgradm(1,:) = [];
        vgradf = vgradm(:);

        %%
        Mus = reshape(mus, [d,s]);
        rMus = Mus - sum(Mus.*X,1).*X;
        mMus = rMus - 2*sum(rMus.*Ob_v,1).*Ob_v;
        mMus(1,:) = [];
        vMus = mMus(:);

        vgradLag = vgradf - vMus;
        gradLagnorm = norm(vgradLag, 2);
       % gradLagnorm=0;
    
        % Compute KKT residual and check the stopping conditions
        KKT_res = qofree_kkt_value(gradLagnorm, -X(:), mus, [], ...
            qofree_manifold_violation(X,'oblique'));
        if isfield(options,'rubRecord'), options.rubRecord(KKT_res); end

        ttime = toc(Time);
        done = KKT_res <= tol || iter >= maxiter || ttime >= maxtime;
        nextDecade = floor(log10(KKT_res));
        if iter == 0, printedDecade = Inf; end
        if iter > 0 && (printyes == 2 || (printyes >= 3 && (iter == 1 || nextDecade < printedDecade || done)) ...
                || (printyes == 1 && (iter == 1 || done || mod(iter,100) == 0)))
            fprintf('Iter: %d, Cost: %f, KKT residual: %.4e, Time: %.4e\n', ...
                iter, Xcost, KKT_res, ttime);
            printedDecade = min(printedDecade,nextDecade);
        end
        if done
            stopreason = double(KKT_res <= tol);
            break;
        end

        useGaussNewton = KKT_res > gaussNewtonThreshold;
        if useGaussNewton
            HL = qo_oblique_hessian(tangentBasis,C,X,[],2*Upsilon/s,A,gaussNewtonShift);
            HL = qo_regularize_hessian(HL,mineigval_correction,true);
        else
            [HL,lowerBound] = qo_oblique_hessian(tangentBasis,C,X,egradf-Mus,2*Upsilon/s,costFactor,0);
            HL = qo_regularize_hessian(HL,mineigval_correction,false,lowerBound);
        end
        solveDirection = qo_direction_solver(HL,Gradc,alpha,betaDiagonal);

        % Solve the first linear system.
        b1 = [-vgradf; zeros(constraint_number,1)];
        dir_multipliers1 = solveDirection(b1); 
        %dir1 = dir_multipliers1(1:dim);
        m_ineq1 = dir_multipliers1(dim+1:dimsystem);
        
        % Solve the second linear system.
        al_lam3 = alpha.*(min(m_ineq1,0).^3);
        b2 = [-vgradf; al_lam3];
        dir_multipliers2 = solveDirection(b2); 
        dir2 = dir_multipliers2(1:dim);
        multipliers2 = dir_multipliers2(dim+1:dimsystem);
        dir2_norm_nu = norm(dir2,2)^nu;
    
        % If the norm of direction2 is too smaller, then we don't need to 
        % solve the thrid linear system. And using the direction2 as a master
        % search direction.
        if dir2_norm_nu > 1e-16
    
            % Solve the thrid linear system.
            b3 = [-vgradf; al_lam3-dir2_norm_nu*alpha];
            dir_multipliers3 = solveDirection(b3);
            dir3 = dir_multipliers3(1:dim);
            multipliers3 = dir_multipliers3(dim+1:dimsystem);
    
            % Computing the main line serach direction.
            vgptd2 = vgradf'*dir2; vgptd3 = vgradf'*dir3;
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

        %main_e_dir = dir1;
    
        %% Converting the main direction to the tangent space at current iteration point by Algorithm 7 in Huang et al (2017).
        main_dir_norm = norm(main_e_dir,2);
        main_e_dirm = reshape(main_e_dir, [d-1,s]);
        main_dir = [zeros(1,s);main_e_dirm] - 2*sum([zeros(1,s);main_e_dirm].*Ob_v,1).*Ob_v;
                
         %% Computing the correction direction if current point sufficiently close an KKT point.
        if KKT_res < cor_tol
            active_index = (cx+multipliers >= 0);
            active_Gradc = Gradc(:, active_index);
            al_dl_lam = abs(alpha./(sqrt(2)*delta.*multipliers)-1);

            num_act = nnz(active_index);
            if num_act == 0
                omega = main_dir_norm^varrho;
            else
                omega = max(main_dir_norm^varrho,max(al_dl_lam(active_index))^kappa*main_dir_norm^2);         
            end
            % Compute newX_cor and c_i(newx_cor) for i \in active set
            newX_cor = normalize(X+main_dir, 'norm');
            
            active_newx_cor = zeros(num_act,1); 
            i_act = 1;
            for i = 1:constraint_number
                if active_index(i)
                    active_newx_cor(i_act) = -newX_cor(i);
                    i_act = i_act + 1;
                end
            end
            coeff = qo_second_order_correction(HL,active_Gradc',-active_newx_cor-omega);

            %[coeff, ~, ~, ~, ~] = quadprog(HL, [], [], [], [],...
             %   [], [], [], [], optimset('Display','off'));
            
            % Computing the correction direction on tanget space
            if norm(coeff,2) <= main_dir_norm
                cor_e_dir = reshape(coeff, [d-1,s]);
                cor_dir = [zeros(1,s);cor_e_dir] - 2*sum([zeros(1,s);cor_e_dir].*Ob_v,1).*Ob_v;
            else
                cor_dir = 0;
            end
        end
    
        %% curvilinear search
        t = 1; ls = 1; 
        descent = sigma*t*(main_e_dir'*vgradf);
        
        while ls <= ls_max_steps
            if KKT_res < cor_tol
                Dir = t*main_dir + t^2*cor_dir;
            else
                Dir = t*main_dir;
                %Dir.M = Dir.S;
            end
            newX = normalize(X+Dir, 'norm'); % retractionn
            

            newXtA = newX'*A; newsX = sum(newX,2);
            newXcost = -norm(newXtA, 'fro')^2 + Upsilon*(norm(newsX,2)^2/s-1);
            
            % For constriants
            for i = 1:constraint_number
                cnewx = -newX(i);
                if cnewx >= 0
                    ls_tag = 1;
                    break
                else
                    ls_cx(i) = cnewx;
                end
            end
            if ls_tag == 1
                t = t*varsigma;
                descent = varsigma*descent;
                ls_tag = 0;
                ls = ls +1;
                continue
            end

            % Use the quadratic difference when the two costs nearly cancel.
            decrease = newXcost-Xcost;
            if abs(decrease) <= 32*eps(max(1,abs(Xcost)))
                decrease = qo_oblique_cost_difference(X,newX,A,egradf,Upsilon/s);
            end
            if decrease > descent
                t = t*varsigma;
                descent = varsigma*descent;
                ls_tag = 0;
                ls = ls +1;
                continue 
            end

            if ls_tag == 0
                %ls
                break
            end

        end

        % Update variables to new iterate
        X = newX; sX = newsX; 
        XtA = newXtA; Xcost = newXcost;

        if ls <= ls_max_steps
            cx = ls_cx;
        else
            for i = 1:constraint_number
                cx(i) = -X(i);
            end
        end

        % Update gammas, mus and lambdas
        gammas = min(max(m_ineq1,main_dir_norm),gamma_max);
        mus = m_ineq1;  

    end
    xfinal = X; costfinal = Xcost; residual = KKT_res;
    
      
    %% Support functions
    function [Ob_v, Ob_s] = Ob_fun_vs(X, d, s)
        Ob_v = zeros(d,s); Ob_s = zeros(1,s);
        for j = 1:s
            z = X(:,j);
            Ob_s(j) = -sign(z(1));
            z_ae1 = z; 
            z_ae1(1) = z(1) - Ob_s(j)*norm(z,2);
            Ob_v(:,j) = z_ae1/norm(z_ae1,2);
        end
    end
    
    % Calculating the KKT residual at (X, mus)
end
