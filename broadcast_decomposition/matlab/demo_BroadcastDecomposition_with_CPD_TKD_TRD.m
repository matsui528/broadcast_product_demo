addpath('BDfunc');

rng(1);

R0 = 1;
sz = [32,32,32];
A0{1} = rand(sz(1),sz(2),     1,R0);
A0{2} = rand(sz(1),    1, sz(3),R0);
A0{3} = rand(    1,sz(2), sz(3),R0);
Y = BD(A0,R0) + 0.001*randn(sz);

II = size(Y);
N  = ndims(Y);

R=1;
InMaxIter = 5;
OutMaxIter= 1000;
tol = 1e-5;
[A, ~] = BHALS(Y,R,InMaxIter,OutMaxIter,tol);
    
BDrec.params = sum(cellfun(@(x) numel(x),A));
BDrec.Xest   = BD(A,R);
BDrec.psnrs  = 10*log10( mean(Y(:).^2) /mean((Y(:) - BDrec.Xest(:)).^2));

%% CPD
R = 64;
reg = 1e-8;
MaxIter = 1000;
tol = 1e-5;
[A, ~] = CPALS(Y,R,reg,MaxIter,tol);

CPrec.params = sum(cellfun(@(x) numel(x),A));
CPrec.Xest   = CPD(A);
CPrec.psnrs  = 10*log10( mean(Y(:).^2) /mean((Y(:) - CPrec.Xest(:)).^2));

CPrec.params
CPrec.psnrs

%% Tucker
R = [17,17,17];
MaxIter = 1000;
tol = 1e-5;
[G, A, ~] = HOOI(Y,R,MaxIter,tol);

TKrec.params = sum(cellfun(@(x) numel(x),A)) + numel(G);
TKrec.Xest   = TKD(G,A);
TKrec.psnrs  = 10*log10( mean(Y(:).^2) /mean((Y(:) - TKrec.Xest(:)).^2));

%% Tensor Ring
R = [8,8,8];
reg = 1e-8;
MaxIter = 1000;
tol = 1e-5;
[A, ~] = TRALS(Y,R,reg,MaxIter,1e-5);

TRrec.params = sum(cellfun(@(x) numel(x),A));
TRrec.Xest   = TRD(A);
TRrec.psnrs  = 10*log10( mean(Y(:).^2) /mean((Y(:) - TRrec.Xest(:)).^2));

%% show results

figure(1); clf;
subplot(1,2,1);
bar([CPrec.params TKrec.params TRrec.params BDrec.params]);
set(gca,'XTick',1:4,'XTickLabels',{'CPD', 'TKD', 'TRD', 'BD(proposed)'});
ylabel('Number of Parameters');

subplot(1,2,2);
bar([CPrec.psnrs TKrec.psnrs TRrec.psnrs BDrec.psnrs]);
set(gca,'XTick',1:4,'XTickLabels',{'CPD', 'TKD', 'TRD', 'BD(proposed)'});
ylabel('Accuracy (SNR) [dB]');

print('-dpng','comparison_CPD_TKD_TRD_BD');



