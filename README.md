# Stabilizing a 2D drone using Twin Delayed DDPG with Behavioural Cloning
This project consists of the code used in the master Research Project 
'Exploring Drone Control Policies of Actor-Critic MPC to Provide Guarantees on Hover Stability in
Windy Conditions'

Contributors:

- Madiou Diallo
- Sepideh Ghanaat
- Adinath Dundi Mohan Kumar
- Abdelrahman Elbanna
- Jos Simons

---

## General outline
This project is organized into **three modular steps**. These steps are:

- Step 1: Create the expert (MPC) and test it
- Step 2: Imitation Learning (Supervised Learning)
- Step 3: Finetuning (Reinforcement Learning)

Each step can be seperated further into an A and a B part. In the A part, data(structures) are
created or trained, which can be tested in the B part. To enhance cooperation and make tracking 
progress in the development process easier, the code has been made modular. This means that after 
every A part, the results are saved into files, which can be shared between team members or saved
for documentation purposes. The B part can then analyse these saved results.
 
---

## Software requirements
- Matlab Optimization Toolbox
- Matlab Deep Learning Toolbox

---

## Directory structure
```text
project-root/
--- data/              # Contains all datasets used for training the models
--- general_helpers/   # Helper functions used in multiple steps of the  
                       # development pipeline
--- models/            # Mathematical models used in the project
--- pipeline_steps/    # Functions for performing the pipeline steps
--- main.m             # The development pipeline
--- README.md          # Project overview
--- README.pdf         # Project overview (math symbols more readable)
```

---

# Development pipeline
## Pipeline Structure

The pipeline is defined the main.m file. Each of the steps described above has been put into a seperate
matlab section. The sections can either be executed seperately using the 'Run Section' button, or 
all sequentially using the 'Run' button. 

> **IMPORTANT**
> 
> Before running any code, you **must** execute the *top initialization section* of `main.m`.
> This section:
> - Clears the workspace and command window  
> - Sets the correct paths for helper functions  
> - Ensures the environment is properly prepared
>
> Skipping this step may cause errors or missing-function issues.

---
## Step 1 — Create the drone model and MPC 
### Overview of step 1
#### State Space Model
First, the discrete time state space model of the drone is made by the function 
step1a_create_planar_quadrotor based on the continuous time state space model:

$$
x[k+1] = Ax[k] + Bu[k]
$$

$$
y[k] = Cx[k] + Du[k]
$$

#### Linear Quadratic Regulator (LQR)
Based on this model, a Model Predictive Control (MPC) controller is created. More specifically,
this MPC is of the type Linear Quadratic Regulator (LQR). That means, a quadratic cost function
with linear constraints.

$$
\min_{u[k]} \sum_{k=0}^{N_p} (x[k]-x_{ref})^T Q (x[k]-x_{ref}) + x[N_p]^T P x[N_p]+ \Delta u[k]^T R \Delta u[k]
$$

$$
\text{s.t.} \quad \text{Linear constraints}
$$

This LQR is created in the function step1a_create_mpc_planar_quadrotor.

#### Implementation of LQR
To enchance performance, the summation of the cost function is rewritten into one big matrix 
expression. To do so, the x and u values for each step have to be packed together in matrices. For
the U values, this is straightforward, however, for the x values, the dynamics of the system have
to be taken into account. 

To achieve this, to matrices are introduced: $S_x$ and $S_u$. $S_x$ models the influence that the 
state vector has on itself (so basically the A matrix. $S_x$ has the following form:
$$
S_x =
\begin{bmatrix}
A^1 \\
A^2 \\
A^3 \\
\vdots \\
A^{N_p}
\end{bmatrix}
$$

$S_u$ models the influence that the input vector u has on the drone. It is dependent on both the A
and B matrix according to the matrix below:
$$
S_u =
\begin{bmatrix}
B & 0        & 0        & \cdots & 0 \\
A^{1}B & B   & 0        & \cdots & 0 \\
A^{2}B & A^{1}B   & B   & \cdots & 0 \\
A^{3}B & A^{2}B   & A^{1}B   & \cdots & 0 \\
\vdots & \vdots   & \vdots   & \ddots & \vdots \\
A^{N_p-1}B & A^{N_p-2}B & A^{N_p-3}B & \cdots & A^{N_p-N_c}B
\end{bmatrix}
$$

After some algebraic manipulation, the cost function can be brought into a truly quadratic 
programming (QP) form, i.e.
$$
J(V) = \frac{1}{2}V^T H V + f^T V
$$

The resulting matrices for the QP form are:
$$
H = 2 S_u^T  Q_{bar}  S_u + R_{bar} \\
f = 2 S_u^T Q_{bar}  e
$$

where

$$
e = S_x x_0 - X_{ref}
$$

The optimal point is found by QP solver quadprog. To use quadprog, the optimization toolbox is 
required.

Note: the boundaries for the combined state vector X had to be rewritten in terms of U using $S_u$, 
$S_x$ and $x_0$ to be able to use the quadprog solver.

### Tests
As a sanity check, the drone can be tested to fly to a target/ reference point using the defined 
MPC. The test results are displayed graphically using a plot representing the drone trajectory in 
the x-z plane.

### Inputs
#### State Space Model
- Sampling time (Ts)
- Drone mass (m)
- Drone moment of intertia along y-axis (I_yy)
- Gravitational contant g = 9.81 m/s^2

#### LQR
- Prediction Horizon (Np)
- Control Horizon (Nc)
- Penalty on excessive values for internal states (Q)
- Penalty on excessive changes in control parameters (R)
- Bounds on the control parameters (u_min and u_max)
- Bounds on the state vector parameters (x_min and x_max)

#### Test parameters
- Starting point of drone flight (x0)
- Target/ reference point of drone flight (refDemo)
- Number of simulation steps in the test (Tsteps)

### Outputs
- State space model
- MPC

## Step 2 — Imitation Learning (Supervised Learning)
### Overview of step 2
The goal of this step is to train a neural network to mimic the input-output behaviour of the MPC, 
treating the MPC as a black box. This network can then be used as an informed prior to the policy 
network in step 3 of this project.

To do so, the first task is to gather 'expert' data by performing numerous simulations of drone 
flights controlled by the MPC. Then, supervised learning is used to fit the neural network to the 
expert data.

### Tests
The performance of the neural network is tested in two ways:
1. A validation set is seperated from the dataset from step 1. This validation set is used to
   calutate Mean Squared Error (MSE).
2. Two simulation of the drone flight to a target/reference point: one using the MPC, the other the
   neural network. These simulations are visualised in one plot. 

### Inputs
#### Expert data generation
- Number of expert trajectories (nEpisodes)
- Number of steps per episode (episodeLenghth)
- Ranges defining box from which target/reference points can be sampled (xRange and zRange)
- The starting point of every trajectory (x0)
- Seed for sampling the target/reference points (seed)

#### Neural network
- Number and sizes of hidden layers (hiddenSizes)
- Maximum number of epochs (full pass of all training data points) (maxEpochs)
- Fraction of the dataset that is used for training the network (trainFraction)
- Seed for random shuffling the dataset before splitting into training and test set (seed)

#### Test parameters
- Target/ reference point of drone flight (refTest)
- Number of simulation steps in the test (TstepsTest)

Note: hiddenSizes is a row vector. The number of entries determines the number of hidden layers.
The individual entries specify the number of neurons in the specific layer.

### Outputs
- File containing the expert data
- Parameters of the resulting neural network

## Step 3: Finetuning (Reinforcement Learning)
### Overview of step 3
#### Introduction of disturbances
In step 3, the neural network (policy network) of step 2 is improved using reinforcement learning.
Two different agents are trained. They have the same starting point (the network from step 2). 
However, the environment in which they are trained is different. These are:
- a non disturbed environment
- a disturbed environment

The disturbances model wind. These are values drawn from a normal distribution coupled addititive
into the state equation of the state space model:

$$
x[k+1] = Ax[k] + Bu[k] + w
$$

#### TD3 algorithm
The algorithms to train both agents is the same. Both are trained by a variant of Twin Delayed DDPG
(TD3). In TD3, there are 6 neural networks in total:
- policy network
- target policy network
- Q-value network 1
- target Q-value network 1
- Q-value network 2
- target Q-value network 2

Check [OpenAI's explanation][TD3] for a complete explanation of the algorithm. The bottom line is 
that every state-action pair gets a value on its desirability for reaching the goal (Q-value). 
Based on these Q values, the policy network gets updated. 

To learn the Q values using only one network, that would require the Q network to optimize on itself,
which creates very unstable learning behaviour. Therefore, a second network is introduced: the 
target network. This is a slightly modified version of the Q network. This is the main idea behind
DDPG.

DDPG can create very high 'spikes' (overestimations) for certain Q values. To flatten these spikes out, TD3 modifies 
DDPG in a couple of ways:
- introduction of second Q network and target Q network (minimal value of the Q values for a 
  state-action pair is chosen in every iteration (twin)
- don't update the target networks every step, but only after a certain number of iterations (delay)
- limit the action (control) values

#### Behavioural cloning
On top of these modifications, this project uses an extra method to reduce the influence of spikes 
in the Q function, namely 'Behavioural Cloning'. The policy network is not only updated based on 
the Q values, but also on the difference between the prediction of the neural network and the 
expert. $\lambda_{BC}$ is used to balance these two factors.

$$
\nabla_{\theta} = \frac{1}{|B|}\sum_{\text{datapoints}} \Big(Q(s,a) - \lambda_{BC} ||u_{RL} - u_{MPC} ||^2 _2 \Big)
$$

The full TD3+BC algorithm can be found in the attachment of the project report.

### Code structure
The code to make this algorithm work is quite extensive. The main script is train_RL_agents.m. 
This file starts with a wrapper function, in which all experiments including the parameters are 
defined. For both training cases (non-disturbed and disturbed environment) train_td3bc_mpcmatch is 
called, which runs the actual TD3+BC algorithm. 

To make this algorithm work, a lot of helper functions are needed. Below, the helper functions defined
in the train_RL_agents.m file are listed and described:

#### 1. Functions for updating networks
- `td3_update_critics` (updates the main Q networks)
- `td3bc_update_actor` (updates the main policy network)
- `critic_gradients` (calculates gradient for adam solver in td3_update_critics)
- `actor_gradients_td3bc`(calculates the actor gradient for td3bc_update_actor (here the BC term is 
    included))
- `critic_predict_batch` (calculates the Q value of the next state action pair (used by the target
    networks for the target value in the Mean Squared Bellman Error)
- `actor_predict_batch` (samples next actions for critic_predict_batch)
- `actor_predict_from_net` (calculates single u value from the actor network, is pushed to the buffer in 
    (s,a,r,s',d,u_exp) format
- `soft_update` (performs polyak averaging (for updating the target networks))

#### 2. Buffer helper functions
- `replay_buffer` (creates a replay buffer)
- `buf_push` (pushes an element into the buffer)
- `buf_sample` (generates a batch from the buffer)

#### 3. Functions for building actor network
- `build_actor_dlnet_from_supervised` (builds actor network from network from imitation learning)
- `getfield_safe`
- `input_affine_from_process`
- `output_reverse_affine_from_process`
- `get_process_settings` 

#### 4. Functions for building the critic networks
- `build_critic_dlnet` (builds the critic networks (regular neural network)

#### 5. General helper functions
- `clamp_dl` (clamp action values between feasible bounds (helper function for actor_gradients_td3bc))
- `computeStateScalesFromMPCbounds` (helper function for reward function, adds normalization)

### Tests
Both both agents are tested in both environments. They are evaluated by the following metrics:

- Average return
- Average crash rate
- Average length (length = number of steps needed to reach the target point)

### Inputs
#### Training inputs
- State space model of the drone (sys)
- MPC object (mpc)
- The IL trained neural network (supAgent)

#### Test inputs
- State space model of the drone (sys)
- MPC object (mpc)
- RL trained agent to be investigated (either agentNom or agentDist)
- Number of reference points (trajectories) in the evaluation (evalRefs)
- Max number of steps in each trajectory (evalSteps)

### Outputs
- An agent trained without disturbances (agentNom)
- An agent trained with disturbances (agentDist)

[TD3]: https://spinningup.openai.com/en/latest/algorithms/td3.html