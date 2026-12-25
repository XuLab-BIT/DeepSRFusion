%one2all   Register each particle to the stack of all the remaining
% particles and iterate
% of particles
%
%   SYNOPSIS:
%       [ superParticle, MT] = one2all3D(Particles, iter, oldM, outdir, sup, sym_flag, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST)
%
%   Input: 
%       Particles
%           Cell array of particles of size 1xN
%       iter
%           the number of iterations
%       oldM
%           (NOT IMPLEMENTED)
%       outdir
%           output directory to store final super-particle
%       sup
%           data-driven template
%       sym_flag
%           flag for imposing symmetry prio knowledge
%       USE_GPU_GAUSSTRANSFORM 
%           1/0 for using GPU/CPU
%       USE_GPU_EXPDIST 
%           1/0 for using GPU/CPU
%
%   Output:
%       superParticle
%           the resulting fused particle
%       MT
%           (NOT IMPLEMENTED) Total transformation parameters (rotation+
%           translation). MT is an 4x4xNxiter matrix.
%
% (C) Copyright 2018-2020      
% Faculty of Applied Sciences
% Delft University of Technology
%
% Hamidreza Heydarian, November 2020.
%
% Licensed under the Apache License, Version 2.0 (the "License");
% you may not use this file except in compliance with the License.
% You may obtain a copy of the License at
%    http://www.apache.org/licenses/LICENSE-2.0


function [ superParticle,particles_all_iter, MT] = one2all3D_sim(Particles, iter,scale, outdir, sup, sym_flag, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST,pixel_size)

    disp('Bootstapping is started  !');
    
    % Computed the weights for resampling
    [density] = visualizeSMLM3D(sup, 0.1, 0);
    weight = density/max(density);

    % initialization
    initParticle.points = [];
    initParticle.sigma = [];
    N = numel(Particles);

    scale = scale/pixel_size * ones(1, iter); % 0.1 10 5 xi 24.11.12

    particles_all_iter = cell(1);
%     scale = [10 ,10,10,10 ,10,10,10 ,10,10,10,...
%         0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5];
%         scale = [5,5,5,5,5,1,1,1,1,1];
   
    % Stack all points together
    for i=1:N
        initParticle.points = [initParticle.points;Particles{1,i}.points/pixel_size];
        initParticle.sigma = [initParticle.sigma;Particles{1,i}.sigma/pixel_size];        
    end
    
    superParticle{1} = initParticle.points*pixel_size;
    

    % one-to-all registration, excludes each particle from the superparticle
    % and then register it to the rest
    for j=1:iter
        for i=1:N
            Particles{1,i}.points = Particles{1,i}.points/pixel_size;
            Particles{1,i}.sigma = Particles{1,i}.sigma/pixel_size;
            Particles{1,i}.gt_model = Particles{1,i}.gt_model/pixel_size;        
        end
%         disp(num2str(scale(j)));
        tmpParticle.points = [];
        tmpParticle.sigma = [];        
        tic;
        for i=1:N

            if (~mod(i,5)) % mod computes remainder
                disp(['iter #' num2str(j) ' of ' num2str(iter) ': registering particle #' num2str(i) ' on initial ']);
            end
            M = Particles{1,i}; 
%             scale =mean(M.sigma(:,1));%   
            [curWeight, S] = delParticle3D(Particles, initParticle, i, weight); % Delete the i-th point
%             [parameter{j,i}, ~, ~] = pairFitting3D_parallel(M, S, curWeight, scale(j), j, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST);
%             S.points = fuseLocsNearby(S,0.002);
            [parameter{j,i}, ~] = pairFitting3D_parallel_xi(M, S, curWeight, scale, j, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST);

            if sym_flag
                % with 8-fold symmetry assumption of NPC
                tmpParticle.points = [tmpParticle.points; rotate_by_pifourth3d(transform_by_rigid3d(M.points, parameter{j,i}))];
                Particles{1,i}.points = rotate_by_pifourth3d(transform_by_rigid3d(M.points, parameter{j,i}));
%             elseif j == iter
%                 % with 8-fold symmetry assumption of NPC
%                 tmpParticle.points = [tmpParticle.points; rotate_by_pifourth3d(transform_by_rigid3d(M.points, parameter{j,i}))];
%                 Particles{1,i}.points = rotate_by_pifourth3d(transform_by_rigid3d(M.points, parameter{j,i}));
            else
                % wihtout 8-fold symmetry assumption of NPC
                tmpParticle.points = [tmpParticle.points; (transform_by_rigid3d(M.points, parameter{j,i}))];            
                Particles{1,i}.points = (transform_by_rigid3d(M.points, parameter{j,i}));
                
                Particles{1,i}.gt_model= (transform_by_rigid3d(M.gt_model, parameter{j,i}));
%             else
                % muticolor
%                 tmpParticle.points = [tmpParticle.points; (transform_by_rigid3d(M.points, parameter{j,i}))];            
%                 Particles{1,i}.points = (transform_by_rigid3d(M.points, parameter{j,i}));
%                 Particles{1,i}.gt_model= (transform_by_rigid3d(M.gt_model, parameter{j,i}));
%                 Particles{1,i}.points_anti= (transform_by_rigid3d(M.points_anti, parameter{j,i}));
%                 
            end
            
            Particles{1,i}.sigma = M.sigma;
            tmpParticle.sigma = [tmpParticle.sigma; M.sigma];
            

        end
        for i=1:N
            Particles{1,i}.points = Particles{1,i}.points*pixel_size;
            Particles{1,i}.sigma = Particles{1,i}.sigma*pixel_size;    
            Particles{1,i}.gt_model = Particles{1,i}.gt_model*pixel_size;
        end
        particles_all_iter{1,j} = Particles;
        a = toc;
        disp(['iter #' num2str(j) '... done in ' num2str(a) ' seconds']); 
        superParticle{j+1} = tmpParticle.points*pixel_size; 
        initParticle = tmpParticle;
        [density] = visualizeSMLM3D(superParticle{j+1}, 0.1, 0); % def=0.05
        weight = density/max(density);
    
    end
 
    % Concatenate all previous registration parameters (not
    % implemented) Modified and added on 24.11.8
    MT = zeros(4,4,N,iter);
    

    % save to disk
    save([outdir '/superParticle'], 'superParticle');
    
    disp('Bootstapping is done  !');
    
end