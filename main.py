import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class EKF:
        def __init__(self, dt, vk, sigmav, sigmaw, sigmam, P0 = None):
                self.dt = dt
                self.vk = vk
                self.sigmav = sigmav
                self.sigmaw = sigmaw
                self.sigmam = sigmam

                # State transition jacobian
                self.F = np.array([[1, 0, -vk * np.sin(0) * dt],
                                [0, 1, vk * np.cos(0) * dt],
                                [0, 0, 1]])

                # Process noise jacobian
                self.L = np.array([[np.cos(0) * dt, 0],
                                [np.sin(0) * dt, 0],
                                [0, dt]])

                # Process noise covariance
                self.Q = np.diag([sigmav**2, sigmaw**2])

                # Measurement noise covariance
                self.R = np.diag([sigmam**2, sigmam**2])
                
                # Estimation error covariance P0+
                self.P = np.eye(3) if P0 is None else P0.copy()
                
                # Measurement matrix
                self.H = np.array([[1, 0, 0],
                                [0, 1, 0]])

        def process_model(self, x, u):
                p_x, p_y, psi = x
                vk, omega = u

                p_x += vk * np.cos(psi) * self.dt      #add to previous position 
                p_y += vk * np.sin(psi) * self.dt
                psi = np.arctan2(np.sin(psi + omega * self.dt), np.cos(psi + omega * self.dt))

                return np.array([p_x, p_y, psi])

        def measurement_model(self, x):
                return self.H @ x

        def predict(self, x, u):
                _, _, psi = x   #predict step only needs the heading angle for the jacobians
                vk, _ = u       #predict step only needs the linear velocity for the jacobians
                
                # Update F and L
                F = np.array([[1, 0, -vk * np.sin(psi) * self.dt],
                                [0, 1, vk * np.cos(psi) * self.dt],
                                [0, 0, 1]])
                
                L = np.array([[np.cos(psi) * self.dt, 0],
                                [np.sin(psi) * self.dt, 0],
                                [0, self.dt]])
                
                self.P = F @ self.P @ F.T + L @ self.Q @ L.T
                x_new = self.process_model(x, u)
                return x_new
        
        def update(self, x_new, z):
                y = z - self.measurement_model(x_new)   #residual
                
                K = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
                
                x_update = x_new + K @ y
                x_update[2] = np.arctan2(np.sin(x_update[2]), np.cos(x_update[2]))  #normalize heading angle
                
                self.P = (np.eye(3) - K @ self.H) @ self.P @ (np.eye(3) - K @ self.H).T + K @ self.R @ K.T
        
                return x_update

#INITIALIZATION
dt = 0.1
T = 40.0
N = int(T/dt)
t = np.linspace(0, T, N + 1)    #400 states, 401 stored states

#Control inputs for U-shaped trajectory
u = np.zeros((N, 2))    #preallocate memory for control inputs

for k in range(N):
        v = 0.2
        if 10.0 <= t[k] < 30.0:
                omega = np.pi / 20.0
        else:
                omega = 0.0
        u[k] = np.array([v, omega])   

sigmav = 0.05
sigmaw = 0.05
sigmam = 0.05

x0_true = np.array([0.0, 0.0, 0.0])   #initial true state
x0_est = np.array([0.0, 0.0, np.deg2rad(10.0)])    #initial estimated state
P0 = np.diag([sigmam**2, sigmam**2, np.deg2rad(10.0)**2])          #initial estimation error covariance

ekf = EKF(dt, 0.2, sigmav, sigmaw, sigmam, P0)  #Initialize EKF object

x_true = np.zeros((N + 1, 3))   #preallocate memory for true states           
x_dr = np.zeros((N + 1, 3))     #preallocate memory for dead reckoning states
x_ekf = np.zeros((N + 1, 3))      #preallocate memory for EKF estimated states

x_true[0] = x0_true
x_dr[0] = x0_est
x_ekf[0] = x0_est

meas_pts = []
rng = np.random.default_rng()  #random number generator

for k in range(N):
        #Control input noise
        u_meas = u[k] + rng.normal(0, [sigmav, sigmaw])
        
        #True state propagation
        x_true[k + 1] = ekf.process_model(x_true[k], u[k])
        
        #Dead reckoning propagation
        x_dr[k + 1] = ekf.process_model(x_dr[k], u_meas)

        #EKF prediction step
        x_pred = ekf.predict(x_ekf[k], u_meas)
        
        if (k + 1) % 5 == 0:  #Measurement update every 5 steps
                
                #Measurement generation
                z = x_true[k + 1, :2] + rng.normal(0, sigmam, size=2)  #4.1.2 measurement model with noise
        
                #EKF update step
                x_ekf[k + 1] = ekf.update(x_pred, z)
        
                meas_pts.append(z)
        else:
                x_ekf[k + 1] = x_pred
                

meas_pts = np.array(meas_pts)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(x_true[:, 0], x_true[:, 1], 'k--', label='Nominal')
ax1.plot(x_ekf[:, 0], x_ekf[:, 1], label='EKF')
ax1.plot(x_dr[:, 0], x_dr[:, 1], label='Dead reckoning')
ax1.scatter(meas_pts[:, 0], meas_pts[:, 1], s=10, color='gray', alpha=0.6, label='Position samples')
ax1.set_xlabel('World x [m]')
ax1.set_ylabel('World y [m]')
ax1.axis('equal')
ax1.grid(True)
ax1.legend()

ax2.plot(t, np.unwrap(x_true[:, 2]), 'k--', label='Nominal')
ax2.plot(t, np.unwrap(x_ekf[:, 2]), label='EKF')
ax2.plot(t, np.unwrap(x_dr[:, 2]), label='Dead reckoning')
ax2.set_xlabel('Time [s]')
ax2.set_ylabel('Heading [rad]')
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.savefig("plot.png")


