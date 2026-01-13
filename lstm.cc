#include <cstddef>
#include <vector>
#include <random>

class LSTMCell {
    using Tensor = std::vector<std::vector<double>>;

    public:
        LSTMCell(size_t input_size, size_t hidden_size) : input_size_(input_size), hidden_size_(hidden_size) {
            InitializeWeights();
        }

        void Forward(const std::vector<double>& c_prev, const std::vector<double>& h_prev, const std::vector<double> input, std::vector<double>& c_next, std::vector<double>& h_next, std::vector<std::vector<double>> cache) {
            // Forget
            std::vector<double> f_gate(hidden_size_);
            for (int i = 0; i < hidden_size_; ++i) {
                double sum = bf[i];
                for(int j = 0; j < input_size_; ++j) {
                    sum += Wf[i][j] * input[j];
                }

                for (int j = 0; j < hidden_size_; j++) {
                    sum += Uf[i][j] * h_prev[j];
                }
                f_gate[i] = sum;
            }  

            // Input
            std::vector<double> i_gate(hidden_size_);
            for (int i = 0; i < hidden_size_; ++i) {
                double sum = bi[i];
                for(int j = 0; j < input_size_; ++j) {
                    sum += Wi[i][j] * input[j];
                }

                for (int j = 0; j < hidden_size_; j++) {
                    sum += Ui[i][j] * h_prev[j];
                }
                i_gate[i] = sum;
            }  

            // Cell
            std::vector<double> c_candidate(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                double sum = bc[i];
                for (int j = 0; j < input_size_; j++) {
                    sum += Wc[i][j] * input[j];
                }
                for (int j = 0; j < hidden_size_; j++) {
                    sum += Uc[i][j] * h_prev[j];
                }
                c_candidate[i] = sum;
            }

            // Output
            std::vector<double> o_gate(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                double sum = bh[i];
                for (int j = 0; j < input_size_; j++) {
                    sum += Wh[i][j] * input[j];
                }
                for (int j = 0; j < hidden_size_; j++) {
                    sum += Uo[i][j] * h_prev[j];
                }
                o_gate[i] = sum;
            }

            // Conpute c_next and h_next
            c_next.resize(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                c_next[i] = f_gate[i] * c_prev[i] + i_gate[i] * c_candidate[i];
            }

            h_next.resize(hidden_size_);
            std::vector<double> c_tanh(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                c_tanh[i] = Activation::tanh(c_next[i]);
                h_next[i] = o_gate[i] * c_tanh[i];
            }

            // Keep the gate data in cache
            cache.clear();
            cache.push_back(input);
            cache.push_back(h_prev);
            cache.push_back(c_prev);
            cache.push_back(f_gate);
            cache.push_back(i_gate);
            cache.push_back(c_candidate);
            cache.push_back(o_gate);
            cache.push_back(c_tanh); 

        }

        void Backward(const std::vector<double>& dh_next, const std::vector<double>& dc_next, const std::vector<std::vector<double>>& cache, 
                std::vector<double>& dh_prev, std::vector<double>& dc_prev, std::vector<double>& dinput) {
            const std::vector<double>& input = cache[0];
            const std::vector<double>& h_prev = cache[0];
            const std::vector<double>& c_prev = cache[0];
            const std::vector<double>& f_gate = cache[0];
            const std::vector<double>& i_gate = cache[0];
            const std::vector<double>& c_candidate = cache[0];
            const std::vector<double>& o_gate = cache[0];
            const std::vector<double>& c_tanh = cache[0];

            std::vector<double> do_gate(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                double error = dh_next[i] * c_tanh[i];
                do_gate[i] = error * Activation::sigmoid_derivative(o_gate[i]);
            }

            // 细胞状态梯度
            std::vector<double> dc_total(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                dc_total[i] = dc_next[i] + dh_next[i] * o_gate[i] * 
                             Activation::tanh_derivative(c_tanh[i]);
            }
            
            // 遗忘门梯度
            std::vector<double> df_gate(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                df_gate[i] = dc_total[i] * c_prev[i] * 
                            Activation::sigmoid_derivative(f_gate[i]);
            }
            
            // 输入门梯度
            std::vector<double> di_gate(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                di_gate[i] = dc_total[i] * c_candidate[i] * 
                            Activation::sigmoid_derivative(i_gate[i]);
            }
            
            // 候选细胞状态梯度
            std::vector<double> dc_candidate(hidden_size_);
            for (int i = 0; i < hidden_size_; i++) {
                dc_candidate[i] = dc_total[i] * i_gate[i] * 
                                 Activation::tanh_derivative(c_candidate[i]);
            }

            dh_prev.assign(hidden_size_, 0.0);
            dc_prev.assign(hidden_size_, 0.0);
            dinput.assign(input_size_, 0.0);
            
            for (int i = 0; i < hidden_size_; i++) {
                dc_prev[i] = dc_total[i] * f_gate[i];
                
                // 计算dh_prev
                for (int j = 0; j < hidden_size_; j++) {
                    dh_prev[i] += Uf[j][i] * df_gate[j];
                    dh_prev[i] += Ui[j][i] * di_gate[j];
                    dh_prev[i] += Uc[j][i] * dc_candidate[j];
                    dh_prev[i] += Uo[j][i] * do_gate[j];
                }
            }

            for (int i = 0; i < input_size_; i++) {
                for (int j = 0; j < hidden_size_; j++) {
                    dinput[i] += Wf[j][i] * df_gate[j];
                    dinput[i] += Wi[j][i] * di_gate[j];
                    dinput[i] += Wc[j][i] * dc_candidate[j];
                    dinput[i] += Wh[j][i] * do_gate[j];
                }
            }

            AccumulateGradients(input, h_prev, df_gate, di_gate, dc_candidate, do_gate);
        }

        void UpdateWeights(double lr, double momentum = 0.9) {
            // 更新输入权重
            UpdateMatrix(Wf, dWf, vWf, lr, momentum);
            UpdateMatrix(Wi, dWi, vWi, lr, momentum);
            UpdateMatrix(Wc, dWc, vWc, lr, momentum);
            UpdateMatrix(Wh, dWh, vWh, lr, momentum);
            
            // 更新循环权重
            UpdateMatrix(Uf, dUf, vUf, lr, momentum);
            UpdateMatrix(Ui, dUi, vUi, lr, momentum);
            UpdateMatrix(Uc, dUc, vUc, lr, momentum);
            UpdateMatrix(Uo, dUo, vUo, lr, momentum);
            
            // 更新偏置
            UpdateVector(bf, dbf, vbf, lr, momentum);
            UpdateVector(bi, dbi, vbi, lr, momentum);
            UpdateVector(bc, dbc, vbc, lr, momentum);
            UpdateVector(bh, dbh, vbh, lr, momentum);
            
            // 清空梯度
            ClearGradients();
        }

    private:
        size_t input_size_;
        size_t hidden_size_;

        std::vector<std::vector<double>> Wf, Wi, Wc, Wh;  // 输入权重
        std::vector<std::vector<double>> Uf, Ui, Uc, Uo;  // 循环权重
        std::vector<double> bf, bi, bc, bh;          // 偏置
        
        // 梯度存储
        std::vector<std::vector<double>> dWf, dWi, dWc, dWh;
        std::vector<std::vector<double>> dUf, dUi, dUc, dUo;
        std::vector<double> dbf, dbi, dbc, dbh;

        void InitializeWeights() {
            std::random_device rd;
            std::mt19937 gen(rd());
            double scale = sqrt(2.0 / (input_size_ + hidden_size_));
            std::normal_distribution<double> dist(0.0, scale);
            
            // 初始化输入权重
            Wf = InitializeMatrix(hidden_size_, input_size_, dist, gen);
            Wi = InitializeMatrix(hidden_size_, input_size_, dist, gen);
            Wc = InitializeMatrix(hidden_size_, input_size_, dist, gen);
            Wh = InitializeMatrix(hidden_size_, input_size_, dist, gen);
            
            // 初始化循环权重
            Uf = InitializeMatrix(hidden_size_, hidden_size_, dist, gen);
            Ui = InitializeMatrix(hidden_size_, hidden_size_, dist, gen);
            Uc = InitializeMatrix(hidden_size_, hidden_size_, dist, gen);
            Uo = InitializeMatrix(hidden_size_, hidden_size_, dist, gen);
            
            // 初始化偏置
            bf = std::vector<double>(hidden_size_, 0.1);
            bi = std::vector<double>(hidden_size_, 0.1);
            bc = std::vector<double>(hidden_size_, 0.0);
            bh = std::vector<double>(hidden_size_, 0.1);
        }

        std::vector<std::vector<double>> InitializeMatrix(int rows, int cols, std::normal_distribution<double>& dist, std::mt19937& gen) { 
            std::vector<std::vector<double>> matrix(rows, std::vector<double>(cols));
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    matrix[i][j] = dist(gen);
                }
            }
            return matrix;
        }

        // 累积梯度
        void AccumulateGradients(const std::vector<double>& input, const std::vector<double>& h_prev, const std::vector<double>& df_gate, const std::vector<double>& di_gate, const std::vector<double>& dc_candidate, const std::vector<double>& do_gate) {
            // 累积输入权重梯度
            for (int i = 0; i < hidden_size_; i++) {
                for (int j = 0; j < input_size_; j++) {
                    dWf[i][j] += df_gate[i] * input[j];
                    dWi[i][j] += di_gate[i] * input[j];
                    dWc[i][j] += dc_candidate[i] * input[j];
                    dWh[i][j] += do_gate[i] * input[j];
                }
            }
            
            // 累积循环权重梯度
            for (int i = 0; i < hidden_size_; i++) {
                for (int j = 0; j < hidden_size_; j++) {
                    dUf[i][j] += df_gate[i] * h_prev[j];
                    dUi[i][j] += di_gate[i] * h_prev[j];
                    dUc[i][j] += dc_candidate[i] * h_prev[j];
                    dUo[i][j] += do_gate[i] * h_prev[j];
                }
            }
            
            // 累积偏置梯度
            for (int i = 0; i < hidden_size_; i++) {
                dbf[i] += df_gate[i];
                dbi[i] += di_gate[i];
                dbc[i] += dc_candidate[i];
                dbh[i] += do_gate[i];
            }
        }

        void UpdateMatrix(std::vector<std::vector<double>>& W, std::vector<std::vector<double>>& dW, std::vector<std::vector<double>>& vW, double lr, double momentum) {
            for (size_t i = 0; i < W.size(); i++) {
                for (size_t j = 0; j < W[i].size(); j++) {
                    vW[i][j] = momentum * vW[i][j] - lr * dW[i][j];
                    W[i][j] += vW[i][j];
                }
            }
        }

        void UpdateBias(std::vector<double>& b, std::vector<double>& db, std::vector<double>& vb, double lr, double momentum) {
            for (size_t i = 0; i < b.size(); i++) {
                vb[i] = momentum * vb[i] - lr * db[i];
                b[i] += vb[i];
            }
        }
        
        void ClearGradients() {
            for (auto& row : dWf) fill(row.begin(), row.end(), 0.0);
            for (auto& row : dWi) fill(row.begin(), row.end(), 0.0);
            for (auto& row : dWc) fill(row.begin(), row.end(), 0.0);
            for (auto& row : dWh) fill(row.begin(), row.end(), 0.0);
            
            for (auto& row : dUf) fill(row.begin(), row.end(), 0.0);
            for (auto& row : dUi) fill(row.begin(), row.end(), 0.0);
            for (auto& row : dUc) fill(row.begin(), row.end(), 0.0);
            for (auto& row : dUo) fill(row.begin(), row.end(), 0.0);
            
            fill(dbf.begin(), dbf.end(), 0.0);
            fill(dbi.begin(), dbi.end(), 0.0);
            fill(dbc.begin(), dbc.end(), 0.0);
            fill(dbh.begin(), dbh.end(), 0.0);
        }

};

class LSTM {
    public:
        using Tensor2D = std::vector<std::vector<double>>;
        using Tensor1D = std::vector<double>;

        LSTM(int input_size, int hidden_size, int output_size, int num_layers = 1)
            : input_size_(input_size),
              hidden_size_(hidden_size),
              output_size_(output_size),
              num_layers_(num_layers) {

            for (int i = 1; i <= num_layers_; ++i) {
                layers_.push_back(LSTMCell(input_size_, hidden_size_));
            } 

            std::random_device rd;
            std::mt19937 gen(rd());
            double scale = sqrt(2.0 / (hidden_size + output_size));
            std::normal_distribution<double> dist(0.0, scale);
            
            Wh_.resize(output_size_, std::vector<double>(hidden_size_));
            for (int i = 0; i < output_size_; i++) {
                for (int j = 0; j < hidden_size_; j++) {
                    Wh_[i][j] = dist(gen);
                }
            }
            
            bh_.assign(output_size_, 0.0);
        }

        Tensor1D Forward(const Tensor2D& x) {
            int seq_len = x.size();
            Tensor2D h(num_layers_ + 1, Tensor1D(hidden_size_, 0.0));
            Tensor2D c(num_layers_ + 1, Tensor1D(hidden_size_, 0.0));
            std::vector<Tensor2D> caches(seq_len);

            for (int t = 0; t < seq_len; ++t) {
                Tensor1D input = x[t];
                for (int l = 0; l < num_layers_; ++l) {
                    Tensor1D h_next, c_next;
                    Tensor2D cache;
                    auto& lstm = layers_[l];
                    lstm.Forward(c[l], h[l], input, h_next, c_next, cache);

                    h[l + 1] = h_next;
                    c[l + 1] = c_next;
                    input = h_next;
                }
            }

            Tensor1D output(output_size_, 0.0);
            const Tensor1D& last_hidden = h[num_layers_];
            for (int i = 0; i < output_size_; ++i) {
                double sum = bh_[i];
                for (int j = 0; j < hidden_size_; ++j) {
                    sum += Wh_[i][j] * last_hidden[j];
                }
                output[i] = sum;
            }

            return output;
        }
        
    private:

        int input_size_;
        int hidden_size_;
        int output_size_;
        int num_layers_;
        std::vector<LSTMCell> layers_;

        Tensor2D Wh_;
        Tensor1D bh_;
};

int main() {
    return 0;
}
