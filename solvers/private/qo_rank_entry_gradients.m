function J = qo_rank_entry_gradients(U, V, Uperp, Vperp, rows, cols)
% Columns are the tangent coordinates of the selected entry gradients.
% The blocks match the column-major S, Up and Vp coordinates of the solver.
count = numel(rows);
left = U(rows,:).';
right = V(cols,:).';
J = [columnProducts(left,right); ...
     columnProducts(Uperp(rows,:).',right); ...
     columnProducts(Vperp(cols,:).',left)];

    function K = columnProducts(A,B)
        K = reshape(reshape(A,size(A,1),1,count).*reshape(B,1,size(B,1),count), ...
            size(A,1)*size(B,1),count);
    end
end
