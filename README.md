# Neuron Studio

An interactive teaching lab for neural networks. Trace the inputs, weights, and outputs of a CNN, multilayer perceptron, RNN, or Transformer encoder. [Open Neuron Studio](https://hracha.github.io/neuron-studio/).

Use **Play network** in the overview to follow the selected example from input to output. It plays every calculation in each layer before moving on. Pause, resume, or step between calculations across layer boundaries. Select a layer in the overview to jump directly to it.

Use **Network settings** to change the CNN’s filter size, convolution stride, zero padding, or pooling stride, the MLP’s hidden activation, the RNN’s recurrent weight, or the Transformer’s attention temperature. Changing a setting recomputes the output and updates playback for the current layer. The convolution view marks the added zeros and shows how the settings determine the feature-map size.

In **CNN → Convolution**, edit any cell under **Filter weights** to recalculate the feature map. Editing pauses playback at the current output cell. **Reset filter** returns the selected filter and size to their preset.

The [training playground](https://hracha.github.io/neuron-studio/training.html) lets you train a small network and watch its decision boundary change.

GitHub Pages publishes the `docs/` folder from the `main` branch. Edit the site files in `docs/` and push to `main` to publish an update.

To preview locally, open `docs/index.html` in a browser.
