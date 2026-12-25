function [ superParticle,particles_all_iter] = one2all3D_xi(Particles, iter,scale, outdir, sup, sym_flag, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST)

    disp('Bootstapping is started  !');
    
    % computed the weights for resampling
    [density] = visualizeSMLM3D(sup, 0.1, 0);
    weight = density/max(density);

    % initialization
    initParticle.points = [];
    initParticle.sigma = [];
    N = numel(Particles);
    scale = scale * ones(1, iter); % 0.1 10 5 xi 24.11.12
    particles_all_iter = cell(1);
   
    
    for i=1:N        
        initParticle.points = [initParticle.points;Particles{1,i}.points];
        initParticle.sigma = [initParticle.sigma;Particles{1,i}.sigma];      
    end
    
    superParticle{1} = initParticle.points;
    

    % one-to-all registration, excludes each particle from the superparticle
    % and then register it to the rest
    for j=1:iter
%         disp(num2str(scale(j)));
        tmpParticle.points = [];
        tmpParticle.sigma = [];        
        tic;
        for i=1:N

            if (~mod(i,5)) % mod computes remainder
                disp(['iter #' num2str(j) ' of ' num2str(iter) ': registering particle #' num2str(i) ' on initial ']);
            end
            M = Particles{1,i}; 
            [curWeight, S] = delParticle3D(Particles, initParticle, i, weight); % Delete the i-th point
            [parameter{j,i}, ~] = pairFitting3D_parallel_xi(M, S, curWeight, scale(j), j, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST);
            % Actually we don't use symmetry prior knowledge, so this can be modified
            if sym_flag
                % with 8-fold symmetry assumption of NPC
                tmpParticle.points = [tmpParticle.points; rotate_by_pifourth3d(transform(M.points, parameter{j,i}))];
                Particles{1,i}.points = rotate_by_pifourth3d(transform(M.points, parameter{j,i}));
%             elseif j == iter
%                 % with 8-fold symmetry assumption of NPC
%                 tmpParticle.points = [tmpParticle.points; rotate_by_pifourth3d(transform_by_rigid3d(M.points, parameter{j,i}))];
%                 Particles{1,i}.points = rotate_by_pifourth3d(transform_by_rigid3d(M.points, parameter{j,i}));
            else
                % wihtout 8-fold symmetry assumption of NPC

                tmpParticle.points = [tmpParticle.points; (transform_by_rigid3d(M.points, parameter{j,i}))];            
                Particles{1,i}.points = (transform_by_rigid3d(M.points, parameter{j,i}));
                if isfield(Particles{1,i}, 'gt_model')
                    Particles{1,i}.gt_model= (transform_by_rigid3d(M.gt_model, parameter{j,i}));
                end
                if isfield(Particles{1,i}, 'points_anti') % If Particles contains the points_anti variable
                    Particles{1,i}.points_anti= (transform_by_rigid3d(M.points_anti, parameter{j,i}));
                end
            end
            
            Particles{1,i}.sigma = M.sigma;
            tmpParticle.sigma = [tmpParticle.sigma; M.sigma];
            

        end
        particles_all_iter{1,j} = Particles;
        a = toc;
        disp(['iter #' num2str(j) '... done in ' num2str(a) ' seconds']); 
        superParticle{j+1} = tmpParticle.points; 
        initParticle = tmpParticle;
        [density] = visualizeSMLM3D(superParticle{j+1}, 0.1, 0); % def=0.05
        weight = density/max(density);
    
    end

    % save to disk
    save([outdir '/superParticle'], 'superParticle');
    
    disp('Bootstapping is done  !');
    
end
