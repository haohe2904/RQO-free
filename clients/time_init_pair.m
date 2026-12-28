function pair = time_init_pair(client, drawPoint, maxStarts, trial)
% Compare both Phase I methods on exactly the same starts, including retries.
% Each failed fixed-rank attempt adds >=1 to the counter capped at 10.
% Generate the pool outside solver timing, then charge each strategy only
% for generation of the starts it actually uses. No charge for unused draws.
setting = struct('initialpoint','feasible_region','initOnly',true);
setting.initStarts = cell(1,maxStarts);
drawTime = zeros(1,maxStarts);
for j = 1:maxStarts
    t = tic;
    setting.initStarts{j} = drawPoint();
    drawTime(j) = toc(t);
end
order = [1 2];
if mod(trial,2) == 0, order = [2 1]; end
pair = cell(1,2);
for method = order
    setting.initMethod = method; % 1 = REPM-LQH, 2 = SN-MALM-I
    res = client(setting);
    if ~isfield(res,'initMethod') || res.initMethod ~= method
        error('InitPair:ClientVersion','Install both updated clients from the timing package.');
    end
    res.drawSeconds = sum(drawTime(1:res.attempts));
    res.seconds = res.seconds + res.drawSeconds;
    pair{method} = res;
end
end
