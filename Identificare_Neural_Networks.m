load("scope151.mat")
figure
plot(t,u,t,y)
Te = t(2) - t(1);
figure
subplot(211)
plot(t,u); grid on;
subplot(212);
plot(t,y); grid on;
% cursor_info.DataIndex
i1 = 3995;
i2 = 10541;
i3 = 13789;
i4 = 20263;
u_id = u(i1:i2);
y_id = y(i1:i2);
t_id = t(i1:i2);
u_vd = u(i3:i4);
y_vd = y(i3:i4);
t_vd = t(i3:i4);
nB = 1:2;
nA = 1:2;
hiddenSize = 5;
net = narxnet(nB,nA,hiddenSize,'open','trainbr');
net.layers{1}.transferFcn = 'tansig';
net.layers{2}.transferFcn ='purelin';
net.divideFcn ='dividetrain';
net.trainParam.epochs = 2000;
net.trainParam.goal = 1e-20;
net.trainParam.min_grad = 1e-20;
net.trainParam.max_fail = 100;
X_id =con2seq(u_id');
T_id = con2seq(y_id');
[Xs_id, Xi_id, Ai_id, Ts_id] = preparets(net, X_id, {}, T_id);

%% 4) Antrenare
net_tr = train(net, Xs_id, Ts_id, Xi_id, Ai_id);
view(net_tr)
%% 5) Evaluare (open-loop / prediction) (ca în poza 4)
X_vd = con2seq(u_vd');      % 1xN cell
T_vd = con2seq(y_vd');      % 1xN cell

[Xs_vd, Xi_vd, Ai_vd, Ts_vd] = preparets(net, X_vd, {}, T_vd);
Y_vd_hat = net_tr(Xs_vd, Xi_vd, Ai_vd);

y_vd = cell2mat(Ts_vd)';
y_vd_hat = cell2mat(Y_vd_hat)';

N_sim = min(length(y_vd), length(y_vd_hat));

J = norm(y_vd(1:N_sim) - y_vd_hat(1:N_sim));
eMPN = norm(y_vd(1:N_sim) - y_vd_hat(1:N_sim)) / ...
       norm(y_vd(1:N_sim) - mean(y_vd(1:N_sim))) * 100;
figure
plot(t_vd(1:N_sim), y_vd(1:N_sim), t_vd(1:N_sim), y_vd_hat(1:N_sim));
grid on;
legend('y', 'sim');
title('NARX open-loop (one-step-ahead)');
%% 6) Simulare (closed-loop )
net_cl = closeloop(net_tr);

y_vd_hat = net_cl(X_vd);
y_vd_hat = cell2mat(y_vd_hat)';

N_sim = min(length(y_vd), length(y_vd_hat));

J = norm(y_vd(1:N_sim) - y_vd_hat(1:N_sim))
eMPN = norm(y_vd(1:N_sim) - y_vd_hat(1:N_sim)) / ...
    norm(y_vd(1:N_sim) - mean(y_vd(1:N_sim))) * 100
figure
plot(t_vd(1:N_sim), y_vd(1:N_sim), t_vd(1:N_sim), y_vd_hat(1:N_sim));
grid on;
legend('y', 'sim');
title('NARX closed-loop (free-run)');
load("scope170.mat")
figure
plot(t,u,t,y)
Te = t(2) - t(1);
figure
subplot(211)
plot(t,u); grid on;
subplot(212);
plot(t,y); grid on;
% cursor_info.DataIndex
i1 = 3937;
i2 = 10348;
i3 = 13863;
i4 = 20418;
u_id = u(i1:i2);
y_id = y(i1:i2);
t_id = t(i1:i2);
u_vd = u(i3:i4);
y_vd = y(i3:i4);
t_vd = t(i3:i4);


nB = 1:2;
nA = 1:2;
hiddenSize = 5;


net = narxnet(nB,nA,hiddenSize,'open','trainbr');
net.layers{1}.transferFcn = 'tansig';
net.layers{2}.transferFcn ='purelin';
net.divideFcn ='dividetrain';
net.trainParam.epochs = 2000;
net.trainParam.goal = 1e-20;
net.trainParam.min_grad = 1e-20;
net.trainParam.max_fail = 100;

X_id =con2seq(u_id');
T_id = con2seq(y_id');

[Xs_id, Xi_id, Ai_id, Ts_id] = preparets(net, X_id, {}, T_id);

%% 4) Antrenare 
net_tr = train(net, Xs_id, Ts_id, Xi_id, Ai_id);
view(net_tr)
%% 5) Evaluare (open-loop / prediction) (ca în poza 4)
X_vd = con2seq(u_vd');      % 1xN cell
T_vd = con2seq(y_vd');      % 1xN cell

[Xs_vd, Xi_vd, Ai_vd, Ts_vd] = preparets(net, X_vd, {}, T_vd);
Y_vd_hat = net_tr(Xs_vd, Xi_vd, Ai_vd);

y_vd = cell2mat(Ts_vd)';
y_vd_hat = cell2mat(Y_vd_hat)';

N_sim = min(length(y_vd), length(y_vd_hat));

J = norm(y_vd(1:N_sim) - y_vd_hat(1:N_sim));
eMPN = norm(y_vd(1:N_sim) - y_vd_hat(1:N_sim)) / ...
       norm(y_vd(1:N_sim) - mean(y_vd(1:N_sim))) * 100;

figure
plot(t_vd(1:N_sim), y_vd(1:N_sim), t_vd(1:N_sim), y_vd_hat(1:N_sim));
grid on;
legend('y', 'sim');
title('NARX open-loop (one-step-ahead)');
%% 6) Simulare (closed-loop )
net_cl = closeloop(net_tr);

y_vd_hat = net_cl(X_vd);
y_vd_hat = cell2mat(y_vd_hat)';

N_sim = min(length(y_vd), length(y_vd_hat));

J = norm(y_vd(1:N_sim) - y_vd_hat(1:N_sim))
eMPN = norm(y_vd(1:N_sim) - y_vd_hat(1:N_sim)) / ...
    norm(y_vd(1:N_sim) - mean(y_vd(1:N_sim))) * 100
figure
plot(t_vd(1:N_sim), y_vd(1:N_sim), t_vd(1:N_sim), y_vd_hat(1:N_sim));
grid on;
legend('y', 'sim');
title('NARX closed-loop (free-run)');