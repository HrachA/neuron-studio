# Neuron Studio

An interactive teaching lab for neural networks. Trace the inputs, weights, and outputs of a CNN, multilayer perceptron, RNN, or Transformer encoder. [Open Neuron Studio](https://hracha.github.io/neuron-studio/).

Use **Play network** in the overview to follow the selected example from input to output. It plays every calculation in each layer before moving on. Pause, resume, or step between calculations across layer boundaries. Select a layer in the overview to jump directly to it.

Use **Network settings** to change the CNN’s filter size, convolution stride, zero padding, or pooling stride, the MLP’s hidden activation, the RNN’s recurrent weight, or the Transformer’s attention temperature. Changing a setting recomputes the output and updates playback for the current layer. The convolution view marks the added zeros and shows how the settings determine the feature-map size.

In **CNN → Convolution**, choose a **Filter preset** to compare Blur, Sharpen, Edge detection, and the directional edge filters. Switching presets pauses the animation at the current output cell and recalculates the feature map. You can edit any cell under **Filter weights** and use **Reset filter** to restore the selected preset.

Turn on **Compare filters** to show both convolution filters and their feature maps side by side. Choose a preset for each map, then play, pause, or step through both with the same controls. Selecting a cell in either map moves both filters to that image patch.

The [training playground](https://hracha.github.io/neuron-studio/training.html) lets you train a small network and watch its decision boundary change.

GitHub Pages publishes the `docs/` folder from the `main` branch. Edit the site files in `docs/` and push to `main` to publish an update.

To preview locally, open `docs/index.html` in a browser.
