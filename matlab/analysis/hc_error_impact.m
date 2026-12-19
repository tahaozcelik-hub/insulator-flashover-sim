%HC_ERROR_IMPACT Effect of the image-based HC classification error (Module D) on the
%   flashover voltage prediction (Module A).
%
%   1) For a SiR composite insulator, 3 voltage levels x 2 pollution levels,
%      U50 and the safety margin are computed with HC forced to 1..7 (env.HC_override).
%   2) Using the confusion matrix P(predicted | true), the expected U50 error, systematic
%      bias, and probability of a risk-class change are obtained.
%      Compared:
%      - CNN (random split)
%      - CNN (unseen surface color)
%      - Hypothetical manual assessment: 60% correct, 20% adjacent class (+-1).
%   Output: results/ml_hc/hc_u50_impact.csv, results/figures/hc_u50_impact.png

root = startup_project();
prm  = default_params();
S = load(fullfile(root,'data','processed','profile_cache.mat'),'C');  C = S.C;
keys = {C.key};
cases = {'SiR_composite|34.5|c|0', 'SiR_composite|154|c|1', 'SiR_composite|380|c|1'};
poll  = struct('name',{'medium','heavy'}, 'ESDD',{0.10, 0.25}, 'NSDD',{0.10, 0.50});
edges = [-Inf 1.0 1.2 1.5 Inf];

% ---- confusion matrices ------------------------------------------------
CM = struct('name',{},'P',{});
f1 = fullfile(root,'results','ml_hc','random','confusion_best.csv');
f2 = fullfile(root,'results','ml_hc','color','confusion_best.csv');
if isfile(f1), CM(end+1) = struct('name','CNN (random split)','P',readmatrix(f1)); end
if isfile(f2), CM(end+1) = struct('name','CNN (unseen color)','P',readmatrix(f2)); end
f3 = fullfile(root,'results','ml_hc','random_strongaug','confusion_best.csv');
if isfile(f3), CM(end+1) = struct('name','CNN (strong augmentation)','P',readmatrix(f3)); end
Pm = 0.6*eye(7) + 0.2*(diag(ones(6,1),1) + diag(ones(6,1),-1));
Pm = Pm ./ sum(Pm,2);
CM(end+1) = struct('name','Manual (assumed +-1)','P',Pm);

% ---- U50(HC) ----------------------------------------------------------------
rows = {};
U = zeros(7, numel(cases), numel(poll));  MG = U;
for c = 1:numel(cases)
    P = C(strcmp(keys, cases{c})).P;
    for q = 1:numel(poll)
        for hc = 1:7
            env = env_defaults(struct('ESDD',poll(q).ESDD,'NSDD',poll(q).NSDD,'TB',0.5, ...
                'RH',100,'fog',1,'HC_override',hc));
            r = simulate_flashover(P, env, prm);
            U(hc,c,q) = r.U50_kV;  MG(hc,c,q) = r.margin;
        end
    end
end

% ---- error propagation --------------------------------------------------------------
for c = 1:numel(cases)
    for q = 1:numel(poll)
        u = U(:,c,q);  cls = discretize(MG(:,c,q), edges);
        for m = 1:numel(CM)
            Pp = CM(m).P;
            relerr = abs(u' - u) ./ u;                  % (true, predicted)
            bias   = (u' - u) ./ u;
            E_abs  = sum(Pp .* relerr, 2);               % per true HC
            E_bias = sum(Pp .* bias, 2);
            p_cls  = sum(Pp .* (cls' ~= cls), 2);
            p_safe = sum(Pp .* (cls' > cls), 2);        % appearing safer (dangerous)
            rows(end+1,:) = {cases{c}, poll(q).name, CM(m).name, mean(E_abs)*100, ...
                max(E_abs)*100, mean(E_bias)*100, mean(p_cls)*100, mean(p_safe)*100}; %#ok<SAGROW>
        end
    end
end
T = cell2table(rows, 'VariableNames', {'insulator','pollution','classifier', ...
    'U50_err_mean_pct','U50_err_max_pct','U50_bias_pct','risk_class_change_pct', ...
    'false_safe_pct'});
writetable(T, fullfile(root,'results','ml_hc','hc_u50_impact.csv'));
disp(T)
fprintf('\nU50 / U50(HC7) (medium pollution):\n');
disp(array2table(squeeze(U(:,:,1)) ./ U(7,:,1), 'VariableNames', {'kV34_5','kV154','kV380'}, ...
    'RowNames', compose('HC%d', 1:7)))

% ---- figure ---------------------------------------------------------------------------
fg = figure('Visible','off','Position',[100 100 1200 420]);
subplot(1,2,1); hold on
mk = {'o-','s-','d-'};
for c = 1:numel(cases)
    plot(1:7, MG(:,c,1), mk{c}, 'LineWidth',1.3);
    plot(1:7, MG(:,c,2), mk{c}, 'LineStyle','--');
end
yline(1,'r--'); yline(1.2,':'); yline(1.5,':');
xlabel('HC'); ylabel('Safety margin U50 / U_{service}'); grid on
legend({'34.5 kV medium','34.5 kV heavy','154 kV medium','154 kV heavy','380 kV medium','380 kV heavy'}, ...
    'Location','northeast','FontSize',7)
title('SiR composite, class c: effect of HC on the safety margin')
subplot(1,2,2);
sel = strcmp(T.pollution,'medium');
Tm = T(sel,:);
lab = unique(Tm.classifier,'stable');
Y = zeros(numel(cases), numel(lab));
for c = 1:numel(cases)
    for m = 1:numel(lab)
        Y(c,m) = Tm.U50_err_mean_pct(strcmp(Tm.insulator,cases{c}) & strcmp(Tm.classifier,lab{m}));
    end
end
bar(Y); set(gca,'XTickLabel',{'34.5 kV','154 kV','380 kV'}); grid on
ylim([0 1.45*max(Y(:))])
ylabel('Expected |U50 error| [%]'); legend(lab,'Location','northwest','FontSize',8)
title('Impact of HC classification error on the U50 estimate (medium pollution)')
exportgraphics(fg, fullfile(root,'results','figures','hc_u50_impact.png'), 'Resolution',130);
