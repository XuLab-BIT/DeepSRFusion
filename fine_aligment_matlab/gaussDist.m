function likelihood = gaussDist(refLocs,y,x,z,xsigma,ysigma,zsigma, distCutoff, distMode)
    templateAll = zeros([1 size(refLocs.x,2) size(refLocs.x,1)]);   % zero filled vector
    template.x = templateAll;
    template.y = templateAll;
    template.z = templateAll;
    template.n = templateAll;
    template.x(1,:,:)=refLocs.x';
    template.y(1,:,:)=refLocs.y';
    template.z(1,:,:)=refLocs.z';
    template.n(1,:,:)=refLocs.n'.*ones(size(refLocs.x,2),1);
    refLocs = template;
    
    switch distMode
        % Fast mode saves time by only evaluating nearby locs
        % around the model points.
        case 'fast'
            dx = (x - refLocs.x)./xsigma;
            dy = (y - refLocs.y)./ysigma;
            dz = (z - refLocs.z)./zsigma;
%                     lSkip = dx>2*xsigma|dy>2*ysigma|dz>2*zsigma;
%                     dx(lSkip) = inf;
            termR2 = dx.^2 + dy.^2 + dz.^2;
%                     termR2 = reshape(termR2, size(termR2,[1 3]));
            svol = ((2*pi)^(-3/2))./(xsigma.*ysigma.*zsigma);
            
            expDist = zeros(size(termR2));
            l = termR2<distCutoff^2;
%                     expDist(l) = exp(-termR2(l)/2)./sumIntensity;
            expDist(l) =  exp(-termR2(l)./2);
            expDist = template.n.*expDist;
            sumDist = sum(expDist,3);
    end
    likelihood = svol.*sumDist;