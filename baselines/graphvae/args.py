# baselines/graphvae/args.py

### program configuration
class Args():
    def __init__(self):
        ### if clean tensorboard
        self.clean_tensorboard = False

        ### Which CUDA GPU device is used for training (GraphRNN legacy)
        self.cuda = 1  # kept from original

        ### Which GraphRNN model variant is used (kept for compatibility)
        # The simple version of Graph RNN
        # self.note = 'GraphRNN_MLP'
        # The dependent Bernoulli sequence version of GraphRNN
        self.note = 'GraphRNN_RNN'

        ## for comparison, removing the BFS component
        # self.note = 'GraphRNN_MLP_nobfs'
        # self.note = 'GraphRNN_RNN_nobfs'

        ### Which dataset is used to train the model (legacy GraphRNN options)
        self.graph_type = 'grid'

        # if none, then auto calculate (legacy GraphRNN)
        self.max_num_node = None   # max number of nodes in a graph
        self.max_prev_node = None  # max previous node that looks back

        ### network config (legacy GraphRNN)
        if 'small' in self.graph_type:
            self.parameter_shrink = 2
        else:
            self.parameter_shrink = 1
        self.hidden_size_rnn = int(128 / self.parameter_shrink)    # GraphRNN main RNN
        self.hidden_size_rnn_output = 16                            # GraphRNN output RNN
        self.embedding_size_rnn = int(64 / self.parameter_shrink)  # GraphRNN LSTM input
        self.embedding_size_rnn_output = 8                          # GraphRNN output rnn
        self.embedding_size_output = int(64 / self.parameter_shrink)

        # ---- Training & batching (legacy GraphRNN defaults) ----
        self.batch_size = 32
        self.test_batch_size = 32
        self.test_total_size = 1000
        self.num_layers = 4

        ### training config (legacy GraphRNN)
        self.num_workers = 4
        self.batch_ratio = 32
        self.epochs = 3000
        self.epochs_test_start = 100
        self.epochs_test = 100
        self.epochs_log = 100
        self.epochs_save = 100

        self.lr = 0.003
        self.milestones = [400, 1000]
        self.lr_rate = 0.3

        self.sample_time = 2  # sample time in each time step, when validating

        ### output config (legacy GraphRNN)
        self.dir_input = "./"
        self.model_save_path = self.dir_input + 'model_save/'  # only for nll evaluation
        self.graph_save_path = self.dir_input + 'graphs/'
        self.figure_save_path = self.dir_input + 'figures/'
        self.timing_save_path = self.dir_input + 'timing/'
        self.figure_prediction_save_path = self.dir_input + 'figures_prediction/'
        self.nll_save_path = self.dir_input + 'nll/'

        self.load = False  # if load model, default lr is very low
        self.load_epoch = 3000
        self.save = True

        ### baseline config (legacy GraphRNN)
        self.generator_baseline = 'BA'
        self.metric_baseline = 'clustering'

        ### filenames (legacy GraphRNN)
        self.fname = self.note + '_' + self.graph_type + '_' + str(self.num_layers) + '_' + str(self.hidden_size_rnn) + '_'
        self.fname_pred = self.note + '_' + self.graph_type + '_' + str(self.num_layers) + '_' + str(self.hidden_size_rnn) + '_pred_'
        self.fname_train = self.note + '_' + self.graph_type + '_' + str(self.num_layers) + '_' + str(self.hidden_size_rnn) + '_train_'
        self.fname_test = self.note + '_' + self.graph_type + '_' + str(self.num_layers) + '_' + str(self.hidden_size_rnn) + '_test_'
        self.fname_baseline = self.graph_save_path + self.graph_type + self.generator_baseline + '_' + self.metric_baseline

        # ---------------------------------------------------------------------
        # Additions for GraphVAE trainer compatibility (your updated_train.py)
        # ---------------------------------------------------------------------

        # Device string your script may check
        self.device = 'cuda'  # or 'cpu'

        # Feature handling used in updated_train.py:
        #   'id'     -> identity features of size Nmax
        #   'struct' -> use RDKit/struct features from rdkit_graphs.pkl (recommended)
        #   'rdkit'  -> alias for 'struct'
        self.feature_type = 'struct'

        # GraphVAE dimensions expected by your build_model(...)
        self.hidden_dim = 64
        self.latent_dim = 64

        # Some trainer variants expect num_epochs instead of epochs; keep both
        self.num_epochs = 100   # you can increase later
        # keep self.epochs from legacy GraphRNN; not used by updated_train.py but harmless

        # If your code references max_num_nodes directly, allow override here (None -> infer from data)
        self.max_num_nodes = None

        # Batch and workers that updated_train.py reads (override legacy if needed)
        # Using safer small defaults for VAE with padded graphs; change if you want
        self.batch_size = 1
        self.num_workers = 1

        # Learning rate override for GraphVAE training (use your preferred)
        self.lr = 1e-3


# Compatibility helper expected by updated_train.py
def arg_parse():
    """Return an Args instance (for compatibility with train/trainers that expect arg_parse)."""
    return Args()
