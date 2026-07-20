# MiniTorch

[toc]

### Task 0: Fundamentals

- Implementation of basic functions with functional programming
- (Important) Implementation of the Module class
  A very nice example to learn how nn.Module works

### Task 1: AutoDiff

#### 1.1 Classes

Context is capable of saving values temporarily so that we can reuse it during backpropagation. It also saves a `no_grad` boolean that indicates if it should be considered in gradient calculation.

ScalarHistory consists of a Context, the inputs when the ScalarFunction was called, and the last function that was called.

In ScalarFunction class, for every scalar function, we define the forward and backward methods. Forward gives the result and saves used values in Context for later use, backward uses the Context and accumulated gradient to calculate further gradients.

When applied on ScalarLike (Scalar, int, float) objects, it returns a Scalar instance with the forward result and a ScalarHistory which consists of:

1. The ScalarFunction itself as the last function that was called
2. The Context that holds information saved in the forward function
3. All Scalars that was given as input

Scalar is a reimplementation of scalar values, but with the operations (add, minus, divide, and advanced ones like log, exp, etc.) overrided with ScalarFunction implementations and returning Scalar instances. A Scalar instance consists of:

- A ScalarHistory instance
- A variable for gradient accumulation
- The value of the scalar
- A unique ID that is managed with a global counter and a name defaulted to the ID unless specified

Therefore, ScalarFunction classes are never instantiated, and it is only their static methods that are being used, and the computation graph is implicitly represented by the history information inside each Scalar. Also note that because Scalars are mutable, when they are stored inside the ScalarHistory, it works more like a pointer, and there is only one physical object sitting in the memory. Therefore we can trace back the computation graph with the Scalars (also references to Scalars) to perform backpropagation.

#### 1.2 Backpropagation

First we do a topological sort* of relevant Scalars in the computation graph. We do a post-order DFS traversal of the graph starting from the last Scalar (usually the loss), and then the sorting result is simply the traversal order reversed. The correctness is assured by the fact that in post-order traversal, all descendants of a node appears earlier than the node itself.

Then we perform the backpropogation according to the sorted order, and we can collect the gradients of the leaf Scalars.

In the MiniTorch implementation, and possibly also the PyTorch implementation, only leaf Scalars' gradients are saved, and the intermediate Scalars' gradients are calculated then tossed away when their duty is done.

*Note: It isn't topological sort in its broadest sense, because in computation graphs, we know that the starting vertices are the ones we call backward upon. However, in general topological sorting, we don't know and have to identify these vertices beforehand.

### Task 2: Tensors

#### 2.1 TensorData

The structure is largely similar to the Scalar implementation, but since the data inside the Tensor class is a tensor of floats instead of simply floats in the Scalar class, we need to define a new class for tensor data, TensorData.

````python
class TensorData:
    _storage: Storage 		# Storage: TypeAlias = npt.NDArray[np.float64]
    _strides: Strides 		# Strides: TypeAlias = npt.NDArray[np.int32]
    _shape: Shape 				# Shape: TypeAlias = npt.NDArray[np.int32]
    strides: UserStrides 	# UserStrides: TypeAlias = Sequence[int]
    shape: UserShape 			# UserShape: TypeAlias = Sequence[int]
    dims: int
````

For tensor tricks like permute, we can simply generate a new TensorData instance with the same _storage but permuted shapes and strides. The new instance uses the same underlying data but it looks as if the tensor's axes has been permuted on the user's side.

Note: Permute doesn't require the tensor to be contiguous, but view requires.

#### 2.2 Broadcasting

The documents make a very clear explaination of how broadcasting works for MiniTorch, as well as NumPy and PyTorch:

**Rule 1**: Any dimension of size 1 can be zipped with dimensions of size n > 1 by assuming the dimension is copied n times

**Rule 2**: Extra dimensions of shape 1 can be added to a tensor to ensure the same number of dimensions with another tensor

**Rule 3**: Any extra dimension of size 1 can only be implicitly added on the left side of the shape

Note that even if a corresponding dimension is divisable in one way or the other, broadcasting is not permitted, e.g., (2, 3) couldn't be broadcasted to (4, 3).

#### 2.3 Operations

- **Map, Zip**: Enumerate all indices in the output tensor, broadcast the input tensor(s) to the output shape, and get the index in the input tensor(s) that the output tensor index corresponds to. Then we perform the computation and put the result in the output.
- **Reduce**: Enumerate all indices in the output tensor, find all indices that are relevant in the input tensor, then perform the reduction iteratively across the relevant indices, and save the final result in the output. The output is initialized with the reduction's inital value.
- **Contiguous**: The implementation of `contiguous()` is an interesting one. Since an output tensor, when it's just generated, is contiguous, then we can simply make a tensor contiguous by using map with identity operation. Also logically contiguous doesn't touch the tensor at all, so the gradient is directly passed through.

### Task 3: Efficiency

A quick refresher for tiled matrix multiplication, but introducing strides into the picture makes things easier to understand.

### Task 4: Networks

DLC with new operations like convolution and pooling. Nothing much.

### Appendix A: Questions

1. "Numba is a numerical JIT compiler for Python." What is a JIT compiler?
2. The current project seems to treat Numba as a black box that you can somehow use to accelerate parallelizable loops on CPUs and GPUs, but how exactly does this strange thing glue Python with CUDA?