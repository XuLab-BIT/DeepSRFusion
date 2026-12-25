%% Load results
file_path = 'sigam4_dol30_loc20_t2pi.mat';
dataFilePath = 'ExperimentResults';
load([dataFilePath,'\',file_path]);
particle_final = result.cluster_realign_all_iter{1,2}{1,3};
particle_realign = result.dgmr_realign_all_iter{1,2}{1,5};
% particle_dgmr = result.dgmr_realign_all_iter{1,2}{1,1};
superParticle_final = [];
superParticle_realign = [];
superParticle_dgmr = load(['..\checkpoints\test\dgmr_result_row',num2str(1),'.txt']);
for i =1:size(particle_final,2)
    superParticle_final = [superParticle_final;particle_final{1,i}.points];
    superParticle_realign = [superParticle_realign;particle_realign{1,i}.points];
%     superParticle_dgmr = [superParticle_dgmr;particle_dgmr{1,i}.points];
end
data = superParticle_final;

%% Transform back
path_mex_matlab1 = genpath('gausstransform');
path_mex_matlab2 = genpath('expdist');
path_matlab = genpath('MATLAB');
path_picture = genpath('picture');

addpath(path_mex_matlab1);
addpath(path_mex_matlab2);
addpath(path_matlab);
addpath(path_picture);

% CPU/GPU settings (CPU = 0, GPU = 1)
USE_GPU_GAUSSTRANSFORM = 1;
USE_GPU_EXPDIST = 0;
scale = 10;
Model = load('../data/model/nup160_100_50.mat').particles{1,1};
    
[RM,finalParticles] = pairFitting3D_xi(data,Model.coords(:,1:3),  ...
                               scale, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST);
idxZ  = find(finalParticles(:,3) > 100 | finalParticles(:,3) < -100 ...
              | finalParticles(:,2) > 100 | finalParticles(:,2) < -100 ...
              |finalParticles(:,1) >100|finalParticles(:,1) < -100);
finalParticles(idxZ,:) = [];

visualizeCloud3D(finalParticles,5, 0);
visualizeCloud3D(Model.coords(:,1:3),5, 0);

%% Distinguish NR and CR
idxZ_top = find(finalParticles(:,3)>0);
top = finalParticles(idxZ_top,:);
idxZ_bottom = find(finalParticles(:,3)<0);
bottom = finalParticles(idxZ_bottom,:);
[theta_top, rho_top] = cart2pol(top(:,1), top(:,2));
[theta_bottom, rho_bottom] = cart2pol(bottom(:,1), bottom(:,2));

%% Display NR and CR separately
visualizeCloud3D(top,5, 0);
visualizeCloud3D(bottom,5, 0);
visualizeCloud3D(finalParticles,5, 0);
Figure_2D_show(top,['top','_',num2str(i),'.png'],2,2);
Figure_2D_show(bottom,['bottom','_',num2str(i),'.png'],2,2);
Figure_2D_show(finalParticles,['both','_',num2str(i),'.png'],3,2);
%% Plot angle histogram to reveal eight-fold symmetry and uniformity
figure;
edges = 0:0.05:2*pi;
histogram(theta_top+pi,edges);
xlabel('theta');
ylabel('count');
figure;
edges = 0:0.05:2*pi;
histogram(theta_bottom+pi,edges);
xlabel('theta');
ylabel('count');
