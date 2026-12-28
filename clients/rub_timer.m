function [record, read] = rub_timer(tolerances, timeLimit)
% One independent clock per solver call, started after Phase I.
% Only actual outer KKT checks are sent here. A later failure cannot
% erase a hit. NaN denotes an unreached target (including timeouts).
targets = tolerances(:).';
times = nan(size(targets));
record = @observe;
read = @snapshot;
start = tic;

    function observe(residual)
        if ~isfinite(residual), return; end
        hit = isnan(times) & residual <= targets;
        if any(hit)
            elapsed = toc(start);
            if elapsed <= timeLimit
                times(hit) = elapsed;
            end
        end
    end

    function values = snapshot()
        values = times;
    end
end
