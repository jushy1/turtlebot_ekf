import numpy as np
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
             


