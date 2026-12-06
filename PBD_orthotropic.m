clearvars

%% notes
% this code calculates the probe beam deflection (PBD) angle, theta, due to
% deformation of the sample surface caused by thermal expansion

% structure from top to bottom:
% air/ metal coating/ bulk material

% about the property of each layer:
% metal coating: (111) texture or (110) texture
% bulk material: orthotropic with one of the axis the cross-plane direction 

% model for PBD: full model of PBD due to surface deformation for two-layer
% structure

% the index of layers:
% 0: air; 1: metal coating; 2: bulk material

% coordinate system:
% x-axis: in-plane, along one axis of the bulk material
% y-axis: in-plane, along one axis of the bulk material
% z-axis: cross-plane, along one axis of the bulk material

%% parameters of lasers:
ff = logspace(log10(1e6),log10(1e2),5)';  % modulation frequency, (Hz)
w_rms = 8.3e-6; % pump and probe beam radii (m)
r_0 = 9.8e-6; % beam offset (m)
phi = pi/2;
% orientation angle of beam offset relative to
% x-axis of current coordinate system (rad)

A_0 = 0.3e-3;
% amplitude of the ac component of the absorbed power of pump laser (W)
C_probe = 1;
% may not be exactly correct depending on ratio of r_0 and w_rms
% (and on the ratio of the laser beam radii of pump and probe laser)

%% thermal conduction parameters of materials:
% 0: air
sigma_0 = 0.028;  % thermal conductivity (W/m-K)
capac_0 = 1192; % volumetric heat capacity (J/m^3-K)
Dif_0 = sigma_0/capac_0; % thermal diffusivity (m^2/s)

% 1: metal coating
h_1 = 85e-9; % thickness (m)
sigma_1 = 165; % thermal conductivity (W/m-K)
capac_1 = 2.42e6; % volumetric heat capacity (J/m^3-K)
Dif_1 = sigma_1/capac_1; % thermal diffusivity (m^2/s)

% metal coating/ bulk material interface
G_12 = 100e6; % thermal boundary conductance (W/m^2-K)

% 2: bulk material
sigma_x_2 = 0.2;
 % thermal conductivity along x-axis of current coordinate system (W/m-K)
sigma_y_2 = 0.3;
 % thermal conductivity along y-axis of current coordinate system (W/m-K)
sigma_z_2 = 0.4;
 % thermal conductivity along y-axis of current coordinate system (W/m-K)
eta_x_2 = sigma_x_2/sigma_z_2;
eta_y_2 = sigma_y_2/sigma_z_2;
capac_2 = 1.72e6;  % volumetric heat capacity
Dif_z_2 = sigma_z_2/capac_2;

%% thermal expansion and elastic deformation parameters of materials

% 1: metal coating
alpha_T_1 = 23.1e-6; % linear CTE
rho_1 = 2.70e3; % mass density (kg/m^3)
C11_0_1 = 107.4e9; % elastic constant C11 (Pa)
C12_0_1 = 60.5e9; % elastic constant C12 (Pa)
C44_0_1 = 28.3e9; % elastic constant C44 (Pa)
flag_texture = 1; % 1 for (111) tecture; 2: for (110) texture
if flag_texture<2
    % effective elastic constants for film with (111) texture:
    C11_1 = (C11_0_1 + C12_0_1 + 2*C44_0_1)/2;
    C22_1 = C11_1;
    C33_1 = (C11_0_1 + 2*C12_0_1 + 4*C44_0_1)/3;
    C12_1 = (C11_0_1 + 5*C12_0_1 - 2*C44_0_1)/6;
    C13_1 = (C11_0_1 + 2*C12_0_1 - 2*C44_0_1)/3;
    C23_1 = C13_1;
    C44_1 = (C11_0_1 - C12_0_1 + C44_0_1)/3;
    C55_1 = C44_1;
    C66_1 = (C11_1 - C12_1)/2;
else
    % effective elastic constants for film with (110) texture:
    C11_1 = (9*C11_0_1 + 7*C12_0_1 + 14*C44_0_1)/16;
    C22_1 = C11_1;
    C33_1 =   (C11_0_1   + C12_0_1 + 2*C44_0_1)/2;
    C12_1 = (3*C11_0_1 +13*C12_0_1 - 6*C44_0_1)/16;
    C13_1 =   (C11_0_1 + 3*C12_0_1 - 2*C44_0_1)/4;
    C23_1 = C13_1;
    C44_1 =   (C11_0_1   - C12_0_1 + 2*C44_0_1)/4;
    C55_1 = C44_1;
    C66_1 = (C11_1 - C12_1)/2;
end
beta_1 = (C11_0_1 + 2*C12_0_1)*alpha_T_1;
betax_1 = beta_1;
betay_1 = beta_1;
betaz_1 = beta_1;
% further processing:
C22C11_1 = C22_1/C11_1;
C33C11_1 = C33_1/C11_1;
C12C11_1 = C12_1/C11_1;
C13C11_1 = C13_1/C11_1;
C23C11_1 = C23_1/C11_1;
C44C11_1 = C44_1/C11_1;
C55C11_1 = C55_1/C11_1;
C66C11_1 = C66_1/C11_1;
sqrtC11rho_1 = sqrt((1+(1e-6)*(1i))*C11_1/rho_1);
betaxC11_1 = betax_1/C11_1;
betayC11_1 = betay_1/C11_1;
betazC11_1 = betaz_1/C11_1;

% 2: transversely isotropic bulk material
alpha_T_2_x = 20e-6;
% linear CTE along x-axis of current coordinate system (K^(-1))
alpha_T_2_y = 15e-6;
% linear CTE along y-axis of current coordinate system (K^(-1))
alpha_T_2_z = 30e-6;
% linear CTE along z-axis of current coordinate system (K^(-1))
rho_2 = 980;   % density, (kg/m^3)

% considering that the sample surface may be perpendicular to any of the
% three axes of the bulk material, and the coordinate system is set up
% accordingly as mentioned before, I won't provide the expression for the
% elastic constants under the current coordinate system. I will simply set
% arbitrary numbers to the 9 non-zero elastic constants the current
% coordinate systems as follows; the user of the code need to carefully
% determine them (or at least check if the result is sensitive to them).
% under the current coordinate system:
C11_2 = 210e9;
C22_2 = 230e9;
C33_2 = 200e9;
C12_2 = 100e9;
C13_2 = 50e9;
C23_2 = 70e9;
C44_2 = 50e9;
C55_2 = 40e9;
C66_2 = 80e9;

betax_2 = C11_2*alpha_T_2_x + C12_2*alpha_T_2_y + C13_2*alpha_T_2_z;
betay_2 = C12_2*alpha_T_2_x + C22_2*alpha_T_2_y + C23_2*alpha_T_2_z;
betaz_2 = C13_2*alpha_T_2_x + C23_2*alpha_T_2_y + C33_2*alpha_T_2_z;
% further process:
C22C11_2 = C22_2/C11_2;
C33C11_2 = C33_2/C11_2;
C12C11_2 = C12_2/C11_2;
C13C11_2 = C13_2/C11_2;
C23C11_2 = C23_2/C11_2;
C44C11_2 = C44_2/C11_2;
C55C11_2 = C55_2/C11_2;
C66C11_2 = C66_2/C11_2;
sqrtC11rho_2 = sqrt((1+(1e-6)*(1i))*C11_2/rho_2);
betaxC11_2 = betax_2/C11_2;
betayC11_2 = betay_2/C11_2;
betazC11_2 = betaz_2/C11_2;

%% discretization of reciprocal space
% real space to reciprocal space is by Fourier transform: (x,y) -> (k,xi)
% but for the efficiency of computation, discretization of reciprocal
% space is defined by coordinate system (p,psi)
n_p = 63;
% see my notes for discussion on n_p
% if you are NOT using TOPS in its conventional way

up_p = 8/w_rms;
d_p = up_p/n_p;
pp = d_p:d_p:up_p;

n_psi = 45;
up_psi = pi/2;
d_psi = up_psi/n_psi;
ppsi = 0:d_psi:up_psi;

%% defining the surface displacement in reciprocal space
Z_p_psi_omega = zeros(n_p,n_psi,length(ff));

%% defining the PBD angle, ttheta
ttheta = zeros(length(ff),1);

%% computation

% defining matrix A, B and vector D for each solid layers 1,2
A_1 = zeros(6,6);
B_1 = zeros(6,6);
D_1 = zeros(6,1);
A_1(1,4) = 1;
A_1(2,5) = 1;
A_1(3,6) = 1;
A_1(4,1) = C55C11_1;
A_1(5,2) = C44C11_1;
A_1(6,3) = C33C11_1;
B_1(4,4) = 1;
B_1(5,5) = 1;
B_1(6,6) = 1;
D_1(6) = betazC11_1;

A_2 = zeros(6,6);
B_2 = zeros(6,6);
D_2 = zeros(6,1);
A_2(1,4) = 1;
A_2(2,5) = 1;
A_2(3,6) = 1;
A_2(4,1) = C55C11_2;
A_2(5,2) = C44C11_2;
A_2(6,3) = C33C11_2;
B_2(4,4) = 1;
B_2(5,5) = 1;
B_2(6,6) = 1;
D_2(6) = betazC11_2;

for i_fr = 1:length(ff)
    omega = 2*pi*ff(i_fr);
    qn2_0 = (1i)*omega/Dif_0;
    qn2_1 = (1i)*omega/Dif_1;
    qn2_2 = (1i)*omega/Dif_z_2;
    I_p2 = zeros(n_p,1);
    for i_p = 1:n_p
        p = pp(i_p);
        % heat flux:
        f_s = A_0*exp(-w_rms^2*p^2/8);
        % at sample surface (layer 0/ layer 1 interface)in the unit of W
        for i_psi = 1:n_psi
            psi = ppsi(i_psi);
            k = p*cos(psi);
            xi = p*sin(psi);
            %% computation of temperature
            zeta_0 = sqrt(qn2_0 + p^2);
            zeta_1 = sqrt(qn2_1 + p^2);
            zeta_2 = sqrt(qn2_2 + eta_x_2*k^2 + eta_y_2*xi^2);
            zeta_1h_1 = zeta_1*h_1;

            M1 = zeros(2,2);
            M12 = zeros(2,2);
            M2 = zeros(2,2);

            % cosh(zeta_1h_1) has been taken out from the M1 defined here
            M1(1,1) = 1;
            M1(1,2) = -tanh(zeta_1h_1)/(sigma_1*zeta_1);
            M1(2,1) = -tanh(zeta_1h_1)*sigma_1*zeta_1;
            M1(2,2) = 1;

            % this is complete expression of M12
            M12(1,1) = 1;
            M12(1,2) = -1/G_12;
            M12(2,1) = 0;
            M12(2,2) = 1;

            % cosh(zeta_2h_2) has been taken out from the M2 defined here
            % also, layer 2 is thermally thick, giving
            % tanh(zeta_2h_2) = 1
            M2(1,1) = 1;
            M2(1,2) = -1/(sigma_z_2*zeta_2);
            M2(2,1) = -sigma_z_2*zeta_2;
            M2(2,2) = 1;

            M12M1 = M12*M1;
            M = M2*M12M1;
            G_d = -M(2,2)/M(2,1);
            G_u = 1/(sigma_0*zeta_0);
            G_tot = 1/(1/G_u + 1/G_d);
            % G_d, G_u, and G_tot are thermal resistance, with a unit of m^2-K/W

            theta_s = f_s*G_tot;
            % temperature at the sample surface (layer 0/ layer 1 interface)
            % in the unit of K
            f_s_d = theta_s/G_d;
            % heat flux downward (into the sample)
            % at the sample surface (layer 0/ layer 1 interface)

            % temperature at the top and bottom surface of each layer:
            theta_top_1 = theta_s;
            theta_bot_1 = (M1(1,1)*theta_s + M1(1,2)*f_s_d)*cosh(zeta_1h_1);
            theta_top_2 = (M12M1(1,1)*theta_s + M12M1(1,2)*f_s_d)*cosh(zeta_1h_1);
            % layer 2 is thermall thick and thus only need temperature at top

            % amplitude of thermal wave:
            am_1 = (theta_bot_1 - theta_top_1*exp(-zeta_1h_1))/(exp(zeta_1h_1) - exp(-zeta_1h_1));
            ap_1 = theta_top_1 - am_1;
            am_2 = 0; % layer 2 is thermall thick
            ap_2 = theta_top_2 - am_2;

            %% computation of surface deformation
            k = p/sqrt(2);
            xi = p/sqrt(2);

            % general solution of stress-stain in layer 1:
            A_1(1,3) = C13C11_1*(1i)*k;
            A_1(2,3) = C23C11_1*(1i)*xi;
            B_1(1,1) = k^2 + C66C11_1*xi^2 - omega^2/sqrtC11rho_1^2;
            B_1(2,2) = C22C11_1*xi^2 + C66C11_1*k^2 - omega^2/sqrtC11rho_1^2;
            B_1(1,2) = (C12C11_1 + C66C11_1)*k*xi;
            B_1(2,1) = (C12C11_1 + C66C11_1)*k*xi;
            B_1(3,3) = -omega^2/sqrtC11rho_1^2;
            B_1(3,4) = -(1i)*k;
            B_1(3,5) = -(1i)*xi;
            B_1(4,3) = -C55C11_1*(1i)*k;
            B_1(5,3) = -C44C11_1*(1i)*xi;
            B_1(6,1) = -C13C11_1*(1i)*k;
            B_1(6,2) = -C23C11_1*(1i)*xi;
            D_1(1) = betaxC11_1*(1i)*k;
            D_1(2) = betayC11_1*(1i)*xi;
            inv_A_1 = inv(A_1);
            N_1 = inv_A_1*D_1;
            [Q_1, R_1] = eig(B_1,A_1);
            LAMBDA_1 = zeros(6,1);
            for i = 1:6
                LAMBDA_1(i) = R_1(i,i);
            end
            condi_1 = rcond(Q_1);
            if condi_1 < 2e-16
                pause;
            end
            inv_Q_1 = inv(Q_1);
            U_1 = inv_Q_1*N_1;

            % general solution of stress-stain of in layer 2:
            A_2(1,3) = C13C11_2*(1i)*k;
            A_2(2,3) = C23C11_2*(1i)*xi;
            B_2(1,1) = k^2 + C66C11_2*xi^2 - omega^2/sqrtC11rho_2^2;
            B_2(2,2) = C22C11_2*xi^2 + C66C11_2*k^2 - omega^2/sqrtC11rho_2^2;
            B_2(1,2) = (C12C11_2 + C66C11_2)*k*xi;
            B_2(2,1) = (C12C11_2 + C66C11_2)*k*xi;
            B_2(3,3) = -omega^2/sqrtC11rho_2^2;
            B_2(3,4) = -(1i)*k;
            B_2(3,5) = -(1i)*xi;
            B_2(4,3) = -C55C11_2*(1i)*k;
            B_2(5,3) = -C44C11_2*(1i)*xi;
            B_2(6,1) = -C13C11_2*(1i)*k;
            B_2(6,2) = -C23C11_2*(1i)*xi;
            D_2(1) = betaxC11_2*(1i)*k;
            D_2(2) = betayC11_2*(1i)*xi;
            inv_A_2 = inv(A_2);
            N_2 = inv_A_2*D_2;

            % if this were NOT the last layer
            % the next would simply be
            % [Q_2, R_2] = eig(B_2,A_2);
            % similar to that of layer 1,
            % but since layer 2 IS the last layer,
            % Q_2 and R_2 need to be arranged
            % such that the real part of
            % the first three components
            % of LAMBDA_2 are negative,
            % i.e., real(R_2(i,i)) < 0 for i = 1,2,3
            [Q_raw_2, R_raw_2] = eig(B_2,A_2);
            Q_2 = zeros(6,6);
            R_2 = zeros(6,6);
            count_2 = 0;
            for i = 1:6
                if real(R_raw_2(i,i)) < 0
                    count_2 = count_2 + 1;
                    R_2(count_2,count_2) = R_raw_2(i,i);
                    Q_2(:,count_2) = Q_raw_2(:,i);
                else
                    R_2(i-count_2+3,i-count_2+3) = R_raw_2(i,i);
                    Q_2(:,i-count_2+3) = Q_raw_2(:,i);
                end
            end

            LAMBDA_2 = zeros(6,1);
            for i = 1:6
                LAMBDA_2(i) = R_2(i,i);
            end
            condi_2 = rcond(Q_2);
            if condi_2 < 2e-16
                pause;
            end
            inv_Q_2 = inv(Q_2);
            U_2 = inv_Q_2*N_2;

            % unique solution determined by boundary and continuous conditions:
            BCM = zeros(9,9);
            BCC = zeros(9,1);
            for i_cl = 1:6
                BCM(1:3,i_cl) = Q_1(4:6,i_cl);
                BCM(4:9,i_cl) = Q_1(1:6,i_cl)*exp(LAMBDA_1(i_cl)*h_1);
            end
            for i_cl = 7:9
                BCM(4:6,i_cl) = -Q_2(1:3,i_cl-6)*exp(LAMBDA_2(i_cl-6)*h_1);
                BCM(7:9,i_cl) = -C11_2/C11_1*Q_2(4:6,i_cl-6)*exp(LAMBDA_2(i_cl-6)*h_1);
            end
            for i_rw = 1:3
                sum = 0;
                for jj = 1:6
                    temp = Q_1(i_rw+3,jj)*U_1(jj)*(am_1/(zeta_1-LAMBDA_1(jj)) + ap_1/(-zeta_1-LAMBDA_1(jj)));
                    sum = sum + temp;
                end
                BCC(i_rw) = -sum;
            end
            for i_rw = 4:6
                sum1 = 0;
                sum2 = 0;
                for jj = 1:6
                    temp1 = Q_1(i_rw-3,jj)*U_1(jj)*(am_1*exp(zeta_1h_1)/(zeta_1-LAMBDA_1(jj)) + ap_1*exp(-zeta_1h_1)/(-zeta_1-LAMBDA_1(jj)));
                    temp2 = Q_2(i_rw-3,jj)*U_2(jj)*(am_2/(zeta_2-LAMBDA_2(jj)) + ap_2/(-zeta_2-LAMBDA_2(jj)));
                    sum1 = sum1 + temp1;
                    sum2 = sum2 + temp2;
                end
                BCC(i_rw) = -sum1 + sum2;
            end
            for i_rw = 7:9
                sum1 = 0;
                sum2 = 0;
                for jj = 1:6
                    temp1 = Q_1(i_rw-3,jj)*U_1(jj)*(am_1*exp(zeta_1h_1)/(zeta_1-LAMBDA_1(jj)) + ap_1*exp(-zeta_1h_1)/(-zeta_1-LAMBDA_1(jj)));
                    temp2 = Q_2(i_rw-3,jj)*U_2(jj)*(am_2/(zeta_2-LAMBDA_2(jj)) + ap_2/(-zeta_2-LAMBDA_2(jj)));
                    sum1 = sum1 + temp1;
                    sum2 = sum2 + temp2;
                end
                BCC(i_rw) = -sum1 + (C11_2/C11_1)*sum2;
            end
            J = BCM\BCC;

            % surface thermoelastic displacement:
            w_s_H = Q_1(3,1)*J(1) + Q_1(3,2)*J(2) + Q_1(3,3)*J(3) + Q_1(3,4)*J(4) + Q_1(3,5)*J(5) + Q_1(3,6)*J(6);
            sssum = 0;
            for jj = 1:6
                temp = Q_1(3,jj)*U_1(jj)*(am_1/(zeta_1-LAMBDA_1(jj)) + ap_1/(-zeta_1-LAMBDA_1(jj)));
                sssum = sssum + temp;
            end
            w_s_P = sssum;
            Z_p_psi_omega(i_p,i_psi,i_fr) = -(w_s_H + w_s_P);
        end
    end
end

%% calculation of PBD angle

for i_fr = 1:length(ff)
    I_p2 = zeros(n_p,1);
    for i_p = 1:n_p
        p = pp(i_p);
        Zg = zeros(n_psi,1);
        for i_psi = 1:n_psi
            psi = ppsi(i_psi);
            g_psi_phi = -cos(psi-phi)*sin(p*r_0*cos(psi-phi)) - cos(psi+phi)*sin(p*r_0*cos(psi+phi));
            Zg(i_psi) = Z_p_psi_omega(i_p,i_psi,i_fr)*g_psi_phi;
        end
        I_p2(i_p) = 1/pi*simpson_inte(Zg,d_psi)*exp(-w_rms^2*p^2/8)*p^2;
    end
    ttheta(i_fr,1) = C_probe/pi*simpson_inte(I_p2,d_p);
end

%% plotting
figure(100)
subplot(1,2,1)
semilogx(ff, real(ttheta),'k-','linewidth',1.5); hold on
semilogx(ff, imag(ttheta),'k--','linewidth',1.5); hold on
box on; axis tight;
set(gca,'linewidth',1.5,'fontsize',16,'fontname','Arial');
xlabel('f (Hz)');
ylabel('in, out-of-phase (rad)')
subplot(1,2,2)
loglog(ff, -real(ttheta)./imag(ttheta),'k-','linewidth',1.5); hold on
box on; axis tight;
set(gca,'linewidth',1.5,'fontsize',16,'fontname','Arial');
xlabel('f (Hz)');
ylabel('ratio')

%% self-defined function
function I = simpson_inte(array,pace)
steps = length(array);
edge_sum = sum(array(3:2:steps-2));
mid_sum = sum(array(2:2:steps-1));
I = (1/6)*(2*pace)*(array(1) + 2*edge_sum + 4*mid_sum + array(steps));
end