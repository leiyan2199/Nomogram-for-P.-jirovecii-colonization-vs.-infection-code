library(glmnet)
library(ggplot2)
library(boot)
library(pROC)
library(brglm2)
library(ggrepel)
library(e1071)
library(ROCR)
library(dplyr) 
library(caret)
library(gridExtra)
library(doParallel)
library(foreach)
setwd("C://Users/97921/Desktop/PJP科研项目/避免验证集数据泄露更新/") ############输入分析的样本信息文件
df<-read.table("final.chabu.250528.txt.cp",header = T,sep="\t") #############输入样本信息分析文件

# 生成示例数据（100个样本，51个特征，1个结局变量）

n <- 100
p <- 51
y1<-as.factor(df[,2])
A1<-df[,c(5:55)]
data<-cbind(y1,A1)

# 设置随机种子确保可重复性
set.seed(123)
n <- 100
B <- 2000  # Bootstrap次数
train_indices <- vector("list", B)
test_indices <- vector("list", B)

# 1. 生成并存储所有Bootstrap样本索引
cat("Generating bootstrap samples...\n")
for(i in 1:B) {
  train_idx <- sample(1:n, size = n, replace = TRUE)
  oob_idx <- setdiff(1:n, unique(train_idx))
  
  # 确保OOB样本足够大(至少5个样本)
  if(length(oob_idx) < 5) {
    # 重新抽样直到获得足够大的OOB集
    while(length(oob_idx) < 5) {
      train_idx <- sample(1:n, size = n, replace = TRUE)
      oob_idx <- setdiff(1:n, unique(train_idx))
    }
  }
  
  train_indices[[i]] <- train_idx
  test_indices[[i]] <- oob_idx
}

# 2. 单因素分析循环 ------------------------------------------------
significant_vars <- vector("list", B)

for (i in 1:B) {
  if (i %% 100 == 0) cat("Processing iteration", i, "of", B, "\n")
  
  train_data <- data[train_indices[[i]], ]
  test_data <- data[test_indices[[i]], ]
  
  # 执行单因素分析
  pvals <- sapply(2:ncol(data), function(j) {
    fit <- tryCatch(
      glm(y1 ~ ., data = train_data[, c(1, j)], family = "binomial"),
      error = function(e) return(NULL)
    )
    
    if (!is.null(fit) && !is.null(fit$coefficients) && length(fit$coefficients) >= 2) {
      summary_fit <- summary(fit)
      if (!is.null(summary_fit$coefficients) && nrow(summary_fit$coefficients) >= 2) {
        return(summary_fit$coefficients[2, 4])
      } else {
        return(1)  # 返回不显著
      }
    } else {
      return(1)  # 返回不显著
    }
  })
  
  # 存储显著变量 (P<0.05)
  sig_idx <- which(pvals < 0.05)
  if (length(sig_idx) > 0) {
    significant_vars[[i]] <- colnames(data)[sig_idx + 1]  # +1 因为第一列是 y1
  } else {
    significant_vars[[i]] <- character(0)
  }
}


for (i in 1:B) {
  cat("Bootstrap iteration", i, "P<0.05 variables:", paste(significant_vars[[i]], collapse = ", "), "\n")
}

# 计算每个变量被选中的次数
var_frequency <- table(unlist(significant_vars))
var_frequency <- sort(var_frequency, decreasing = TRUE)

# 输出变量选择频率
cat("\nVariable Selection Frequency:\n")
print(var_frequency) 

########################单因素分析输出p<0.05的出现频率在>=60%的14个变量： PJPCR,DYXZ,ZJDPJT,LY,RA,Mapreads,MONO,MYYZZTZH,LDH,RPM,Alb,Ca,Coverage,JZXFB (CFYDB)
## 3. LASSO回归分析循环 ---------------------------------------------
library(doParallel)
cat("\nPerforming LASSO regression...\n")
# 配置并行计算
cl <- makeCluster(detectCores() - 1)
registerDoParallel(cl)
# 使用c组合结果，确保列表结构正确
results <- foreach(i = 1:B, .combine = c, 
                   .packages = c("glmnet", "pROC", "Matrix"),
                   .errorhandling = "remove") %dopar% {
                     
                     # 使用实际变量列表 (替换固定变量)
                     sig_vars <- significant_vars[[i]]  # 确保significant_vars已定义
                     if(length(sig_vars) == 0) return(NULL)
                     
                     train_data <- data[train_indices[[i]], ]
                     test_data <- data[test_indices[[i]], ]
                     
                     # 准备LASSO数据
                     x_train1 <- as.matrix(train_data[, sig_vars])
                     select_var <-c("ZJDPJT","LY","RA","Mapreads","MONO","LDH","RPM","Alb","Ca","Coverage","CFYDB")
                     select_2   <-c("PJPCR","DYXZ","MYYZZTZH","JZXFB")
                     #new_x_train <- scale(x_train1[, select_var])   ######lasso回归分析
                     new_x_train1 <- x_train1[, select_var]      ######列线图训练集数据
                     new_x_train2 <- x_train1[, select_2]
                     #x_train<- cbind(new_x_train,new_x_train2)    ######lasso回归分析
                     x_train <- cbind(new_x_train1,new_x_train2)  #####列线图训练集
                     y_train <- train_data$y1
                     x_test1 <- as.matrix(test_data[, sig_vars])
                     #new_x_test<-scale(x_test1[, select_var])   ######lasso回归分析
                     new_x_test<-x_test1[, select_var]   #####列线图训练集 
                     new_x_test2<-x_test1[, select_2]
                     x_test <-cbind(new_x_test,new_x_test2)
                     #x_test1 <-cbind(new_x_test1,new_x_test2)   #####列线图训练集
                     y_test <- test_data$y1
                     
                     # 移除零方差特征
                     zero_var <- apply(x_train, 2, sd) == 0
                     if(any(zero_var)) {
                       x_train <- x_train[, !zero_var, drop = FALSE]
                       x_test <- x_test[, !zero_var, drop = FALSE]
                       sig_vars <- sig_vars[!zero_var]
                     }
                     if(ncol(x_train) < 2) return(NULL)
                     
                     # 执行LASSO回归
                     cvfit <- tryCatch({
                       set.seed(i)  # 确保可重复性
                       cv.glmnet(x_train, y_train, family = "binomial", 
                                 alpha = 1, nfolds = 5, type.measure = "deviance")
                     }, error = function(e) NULL)
                     
                     if(is.null(cvfit)) return(NULL)
                     
                     # 测试集预测
                     pred_prob <- predict(cvfit, newx = x_test, s = "lambda.min", type = "response")
                     roc_obj <- roc(y_test, as.numeric(pred_prob))
                     coords_val <- coords(roc_obj, "best", ret = c("sens", "spec", "ppv", "npv"), transpose = TRUE)
                     
                     # 计算AUC值
                     auc_value <- auc(roc_obj)
                     
                     # 提取选择的变量
                     coefs <- coef(cvfit, s = "lambda.min")
                     selected_vars_idx <- which(coefs[-1] != 0)  # 排除截距
                     selected_vars <- if(length(selected_vars_idx) > 0) {
                       rownames(coefs)[selected_vars_idx + 1]  # +1跳过截距
                     } else {
                       character(0)
                     }
                     
                     # 存储关键结果（增加AUC字段）
                     list(
                       iter = i,
                       lambda_min = cvfit$lambda.min,
                       log_lambda_min = log(cvfit$lambda.min),
                       sensitivity = coords_val["sensitivity"],
                       specificity = coords_val["specificity"],
                       ppv = coords_val["ppv"],
                       npv = coords_val["npv"],
                       auc = auc_value,  # 新增AUC值
                       selected_vars = selected_vars,
                       coef_path = as.matrix(cvfit$glmnet.fit$beta),
                       cv_error = cvfit$cvm,
                       cv_lambda = cvfit$lambda,
                       roc_obj = roc_obj  # 保留完整ROC对象用于后续绘制平均曲线
                     )
                     
                     
                     
                     
                     
                   }
stopCluster(cl)


# 4. 结果汇总与分析 ------------------------------------------------
# 计算有效迭代数量
# 过滤无效结果（跳过 NULL 元素）
# 计算平均性能指标
# 修正后的安全提取方法
# 计算平均性能指标
library(magrittr)  # 提供 %>% 运算符
library(dplyr)  

valid_results <- results[!sapply(results, is.null)]  # 移除NULL结果
n_valid <- length(valid_results)

n_fields <- 13
n_models <- length(valid_results) / n_fields  # 总模型数 = 11000 / 11 = 1000
# 将扁平列表转换为分组列表
grouped_list <- lapply(1:n_models, function(i) {
  start_idx <- (i - 1) * n_fields + 1
  end_idx <- i * n_fields
  model_data <- valid_results[start_idx:end_idx]
  
  # 为字段命名（按固定顺序）
  names(model_data) <- c(
    "iter", "lambda_min", "log_lambda_min", 
    "sensitivity", "specificity", "ppv", "npv","auc",
    "selected_vars", "coef_path", "cv_error", "cv_lambda","roc_obj"
  )
  
  return(model_data)
})

# 提取数值型变量并计算均值
mean_values <- sapply(grouped_list, function(model) {
  # 提取auc数值（如果包含字符串）
  auc_value <- if(!is.null(model$auc)) {
    if(is.character(model$auc)) {
      as.numeric(gsub(".*Area under the curve:\\s*([0-9.]+).*", "\\1", model$auc))
    } else {
      model$auc
    }
  } else NA
  
  # 同样的方式处理roc_obj
  roc_obj_value <- if(!is.null(model$auc)) {
    if(is.character(model$auc)) {
      as.numeric(gsub(".*Area under the curve:\\s*([0-9.]+).*", "\\1", model$auc))
    } else {
      model$auc
    }
  } else NA
  
  # 返回数值向量
  c(
    lambda_min = model$lambda_min,
    log_lambda_min = model$log_lambda_min,
    sensitivity = ifelse(is.null(names(model$sensitivity)), NA, model$sensitivity),
    specificity = ifelse(is.null(names(model$specificity)), NA, model$specificity),
    ppv = ifelse(is.null(names(model$ppv)), NA, model$ppv),
    npv = ifelse(is.null(names(model$npv)), NA, model$npv),
    auc = auc_value,
    roc_obj = roc_obj_value
  )
}) %>% 
  t() %>% 
  as.data.frame() %>% 
  summarise(across(everything(), mean, na.rm = TRUE))

print("关键变量平均值：")
print(mean_values)

if(length(grouped_list) > 0) {
  library(pROC)
  
  # 1. 安全提取有效ROC对象
  roc_list <- lapply(grouped_list, function(x) {
    obj <- tryCatch(x$roc_obj, error = function(e) NULL)
    if(!is.null(obj) && inherits(obj, "roc") && !is.na(obj$auc)) obj else NULL
  })
  roc_list <- Filter(Negate(is.null), roc_list)
  
  if(length(roc_list) > 0) {
    # 2. 计算阈值平均曲线
    thresholds <- seq(0, 1, length.out = 500)
    mean_sens <- sapply(thresholds, function(t) {
      mean(sapply(roc_list, function(x) {
        coords(x, t, "threshold", ret = "sensitivity", transpose = TRUE)[1]  # [17]
      }), na.rm = TRUE)
    })
    mean_spec <- sapply(thresholds, function(t) {
      mean(sapply(roc_list, function(x) {
        coords(x, t, "threshold", ret = "specificity", transpose = TRUE)[1]  # [17]
      }), na.rm = TRUE)
    })
    
    # 3. 计算平均AUC及其置信区间
    mean_auc <- mean(sapply(roc_list, function(x) x$auc))
    auc_ci <- ci.auc(roc_list[[1]], conf.level = 0.95)  # 使用默认Bootstrap法 [1][3]
    ######auc_ci <- quantile(sapply(roc_list, function(x) x$auc), probs = c(0.025, 0.975))
    # 4. 仅显示带置信区间的平均曲线
    plot(1 - mean_spec, mean_sens, 
         type = "l", col = "blue", lwd = 2,
         xlab = "1 - Specificity", ylab = "Sensitivity",
         main = sprintf("Threshold-Averaged ROC\nAUC = %.3f (95%% CI: %.3f-%.3f)", 
                        mean_auc, auc_ci[1], auc_ci[2]))  # [5][7]
    
    abline(a = 0, b = 1, lty = 2, col = "red")
    legend("bottomright", 
           legend = sprintf("AUC = %.3f (95%% CI: %.3f-%.3f)", mean_auc, auc_ci[1], auc_ci[2]),
           col = "blue", lty = 1, lwd = 2)
    
    # 5. 控制台输出详细结果
    cat(sprintf("\n=== AUC统计结果 ===
平均AUC值: %.3f
95%%置信区间: [%.3f, %.3f]
基于%d条有效ROC曲线计算\n",
                mean_auc, auc_ci[1], auc_ci[2], length(roc_list)))
    
  } else {
    warning("没有检测到有效的ROC对象")
  }
}


# 统计所有selected_vars的出现频率
var_freq <- table(unlist(lapply(grouped_list, function(model) model$selected_vars)))
freq_df <- data.frame(
  variable = names(var_freq),
  frequency = as.numeric(var_freq),
  percentage = as.numeric(var_freq) / length(grouped_list) * 100
) %>% 
  arrange(desc(frequency))
# 筛选频率>50%的变量
high_freq_vars <- freq_df %>% filter(percentage > 50)
print("高频变量（出现率>50%）：")
print(high_freq_vars)

########################平均系数路径图（降序 Log Lambda）
library(ggplot2)
library(dplyr)
if (!require(viridis)) install.packages("viridis")
library(viridis)
library(viridisLite)
# 获取最大维度
max_dims <- c(
  nrow = max(sapply(grouped_list, function(model) nrow(model$coef_path))),
  ncol = max(sapply(grouped_list, function(model) ncol(model$coef_path)))
)

# 对齐所有矩阵维度
aligned_coefs <- lapply(grouped_list, function(model) {
  mat <- as.matrix(model$coef_path)
  new_mat <- matrix(0, nrow = max_dims["nrow"], ncol = max_dims["ncol"])
  new_mat[1:nrow(mat), 1:ncol(mat)] <- mat
  return(new_mat)
})

avg_coef <- Reduce(`+`, aligned_coefs) / length(grouped_list)



coef_df <- as.data.frame(avg_coef) %>% 
  tibble::rownames_to_column("variable") %>% 
  tidyr::pivot_longer(-variable, names_to = "step", values_to = "coefficient") %>% 
  mutate(step = as.numeric(gsub("V", "", step)))

# Transform step to log(lambda) and reverse order for descending x-axis
coef_df <- coef_df %>%
  mutate(
    log_lambda = log(step),
    log_lambda = -log_lambda  
  ) 

# Plot with customized axis, no grid, and black border
ggplot(coef_df %>% filter(abs(coefficient) > 1e-5),
       aes(x = log_lambda, y = coefficient, color = variable)) +
  geom_line(alpha = 0.6) +
  scale_color_viridis(discrete = TRUE) +
  labs(
    title = "平均系数路径图（降序 Log Lambda）",
    x = "log(Lambda) (降序)"  
  ) +
  theme_minimal() +
  theme(
    panel.grid = element_blank(),  # Remove grid lines 
    panel.border = element_rect(color = "black", fill = NA, linewidth = 0.5)  
  ) +
  scale_x_continuous(breaks = scales::pretty_breaks(n = 5)) 
#################
# 计算平均误差曲线
# 增强版交叉验证误差曲线绘制 -------------------------------------------
valid_results <- results[!sapply(results, is.null)]  # 移除NULL结果
n_models <- length(valid_results) / 13  # 13字段/模型 → 计算模型数量

# 将扁平列表分组为模型列表
grouped_list <- split(valid_results, rep(1:n_models, each = 13, length.out = length(valid_results)))

# 为每个模型字段命名
for (i in seq_along(grouped_list)) {
  names(grouped_list[[i]]) <- c(
    "iter", "lambda_min", "log_lambda_min", 
    "sensitivity", "specificity", "ppv", "npv", "auc",
    "selected_vars", "coef_path", "cv_error", "cv_lambda", "roc_obj"
  )
}

# 计算所有模型λ值的几何平均数作为基准λ序列（防止数值溢出）
lambda_values <- exp(Reduce(`+`, lapply(grouped_list, function(model) {
  if(!is.null(model$cv_lambda)) log(model$cv_lambda) else rep(NA, length(model$cv_lambda))
})) / length(grouped_list))

# 安全截断λ范围（移除可能的NA或极端值）
lambda_values <- lambda_values[!is.na(lambda_values) & is.finite(lambda_values)]


# 计算各lambda点对应的误差矩阵 (B x n_lambda)
error_matrix <- sapply(grouped_list, function(model) {
  if(!is.null(model$cv_error) && !is.null(model$cv_lambda)) {
    # 对齐lambda序列（使用近似插值）
    approx(log(model$cv_lambda), model$cv_error, 
           xout = log(lambda_values))$y
  } else {
    rep(NA, length(lambda_values))
  }
})

# 计算统计量（过滤NA值）
valid_idx <- which(colSums(!is.na(error_matrix)) > 0)
if(length(valid_idx) == 0) stop("No valid error data available!")

error_stats <- data.frame(
  lambda = lambda_values,
  log_lambda = log(lambda_values),
  mean_error = apply(error_matrix[, valid_idx], 1, mean, na.rm = TRUE),
  se_error = apply(error_matrix[, valid_idx], 1, function(x) {
    sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x)))
  })
) 

# 计算95%置信区间
error_stats$lower <- error_stats$mean_error - 1.96 * error_stats$se_error
error_stats$upper <- error_stats$mean_error + 1.96 * error_stats$se_error

# 找到全局最小误差点（忽略NA）
min_error_global <- error_stats[which.min(error_stats$mean_error), ]
avg_lambda <- mean_values$lambda_min
avg_log_lambda <- log(avg_lambda)

# 绘制增强版图形
ggplot(error_stats, aes(x = log_lambda, y = mean_error)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), 
              fill = "steelblue", alpha = 0.2) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_vline(xintercept = avg_log_lambda, 
             linetype = "dashed", color = "red", linewidth = 0.8) +
  geom_point(data = min_error_global, 
             color = "firebrick", size = 4, shape = 18) +
  # 最优值标记
  geom_label(
    aes(x = avg_log_lambda, y = max(upper, na.rm = TRUE) * 0.95,
        label = paste("λ =", signif(avg_lambda, 4))),
    color = "red", fill = "white", size = 4
  ) +
  # 误差区间说明
  geom_text(
    aes(x = min(log_lambda), y = max(upper, na.rm = TRUE) * 0.85,
        label = "阴影区域表示95%置信区间"),
    hjust = 0, color = "grey40", size = 3.5
  ) +
  labs(
    title = "LASSO交叉验证误差曲线 (Binomial Deviance)",
    subtitle = paste("基于", length(valid_idx), "次有效交叉验证"),
    x = "log(λ)", 
    y = "Binomial Deviance",
    caption = paste("最优λ:", signif(avg_lambda, 5), 
                    "| 最小误差:", signif(min_error_global$mean_error, 4))
  ) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5, color = "grey50"),
    panel.grid.major = element_line(color = "grey90"),
    panel.grid.minor = element_blank()
  ) +
  # 自适应坐标轴范围
  coord_cartesian(
    ylim = c(min(error_stats$lower, na.rm = TRUE) * 0.95, 
             max(error_stats$upper, na.rm = TRUE) * 1.05)
  )


#########################################################
#####################
# 首先确认所有高频变量列名
#high_freq_vars$variable <- c(high_freq_vars$variable, "PCT.1") 

required_columns <- c(high_freq_vars$variable, "y1")

high_freq_data <- lapply(grouped_list, function(model) {
  current_data <- train_data[, intersect(model$selected_vars, high_freq_vars$variable), drop = FALSE]
  #current_test_data <- test_data[, intersect(model$selected_vars, high_freq_vars$variable), drop = FALSE]
  # 创建带有所有列名的空data.frame
  full_df <- as.data.frame(matrix(nrow = nrow(current_data), 
                                  ncol = length(required_columns)))
  names(full_df) <- required_columns
  
  # 填充实际数据
  common_cols <- intersect(names(current_data), required_columns)
  full_df[, common_cols] <- current_data[, common_cols]
  full_df$y1 <- train_data$y1
  
  return(full_df)
})

# 合并所有迭代的训练集数据（行合并）
combined_data <- do.call(rbind, high_freq_data)

# 计算变量系数平均值
coef_matrix <- sapply(grouped_list, function(model) {
  coefs <- coef(model$glmnet.fit, s = "lambda.min")  
  coefs[match(high_freq_vars$variable, rownames(coefs)), ]  # 对齐高频变量
})

dim(coef_matrix) <- c(nrow(coef_matrix), ncol(coef_matrix))

#################final可画出图的
library(rms)
library(tidyverse)
#high_freq_vars$variable <- c(high_freq_vars$variable, "PCT.1")  
###########variable<-c("ZJDPJT","RA","JZXFB","LDH","RPM","DYXZ","PJPCR","MYYZZTZH","CFYDB")
##complete_data <- combined_data[, c(high_freq_vars$variable[1,9], "y1")] %>% 
complete_data <- combined_data[, c(as.character(head(high_freq_vars$variable, 9)), "y1")]
  drop_na() 
  ################删除含有NA的行
 ################ complete_data <- na.omit(combined_data[, c(high_freq_vars$variable[1:9], "y1")])
  
nrow(complete_data)  # 确保保留足够样本

dd <- datadist(complete_data)
options(datadist = "dd")
# 使用完整数据重建模型
final_model <- lrm(y1 ~ ., data = complete_data, 
                   x = TRUE, y = TRUE, penalty = 0.2, 
                   maxit = 1000, tol = 1e-9)
nom <- nomogram(final_model, 
                fun = plogis,
                fun.at = c(0.001, 0.5, 0.99, 1),
                lp = T,
                funlabel = "Probability") 
plot(nom, cex.axis = 0.8)
# 列线图校准曲线
plot(calibrate(final_model,method = "boot", B = 1000))
########计算混淆矩阵
library(caret)
# 获取预测概率（在训练集上）
pred_prob <- predict(final_model, type = "fitted")  # 等价于plogis(predict(final_model))
# 默认以0.5为阈值
cutoff <- 0.5  
pred_class <- ifelse(pred_prob > cutoff, 1, 0)

# 确保y1是二进制因子
true_class <- complete_data$y1  
conf_matrix <- table(Predicted = pred_class, Actual = true_class)

# 输出矩阵
print(conf_matrix)

转为因子确保水平相同
pred_class <- factor(pred_class, levels = c(0,1))  
true_class <- factor(true_class, levels = c(0,1)) 

# 计算完整指标
conf_matrix <- confusionMatrix(pred_class, true_class, positive = "1")
print(conf_matrix$table)       # 混淆矩阵
print(conf_matrix$overall)     # 准确率等
print(conf_matrix$byClass)     # 敏感度/特异度等

###################################################
###########################################################残差分布图+ROC

residuals <- residuals(final_model)
# 计算累积残差
cumulative_residuals <- cumsum(residuals)

# 创建数据框
residuals_df <- data.frame(
  index = 1:length(residuals),
  cumulative_residual = cumulative_residuals
)

# 绘制累积残差分布图
library(ggplot2)
boxplot(
  residuals,
  main = "残差箱线图",
  ylab = "残差",
  col = "#1f77b4",  # 箱体填充颜色
  border = "#333333",  # 箱体边框颜色
  outcol = "#ff7f0e",  # 异常值颜色
  outpch = 16,  # 异常值形状
  outcex = 0.5,  # 异常值大小
  cex.axis = 0.9,  # 轴刻度字体大小
  cex.lab = 1.1,  # 轴标题字体大小s
  cex.main = 1.2  # 标题字体大小
)
mean_residual <- mean(residuals)
############################################
# 使用final_model获取预测概率
library(pROC)
pred_prob <- predict(final_model, type="fitted") ###################response
roc_obj <- roc(response = complete_data$y1, predictor = pred_prob)
ci_auc <- ci.auc(roc_obj, method = "bootstrap", boot.n = 5000) 

###95% CI: 0.9689-0.9822
plot(roc_obj,print.auc=T, auc.polygon=T, grid=c(0.1, 0.2), grid.col=c("green","red"), max.auc.polygon=T, auc.polygon.col="skyblue",print.thres=T)
###############################################DCA分析
# 设置参数
# 确保在主环境中已安装并加载 rms 包
# install.packages("rms")  # 如果尚未安装
library(rms)
#library(purrr)
combined_test <- map_dfr(1:length(grouped_list), ~{
  test_data <- data[test_indices[[.]], ]
  if(nrow(test_data) > 0) {
    tibble::add_column(test_data[, intersect(colnames(test_data), c(high_freq_vars$variable,"y1"))],iter = ., .before=1) 
    
  }
}, .id="iter")

combined_test$predicted_prob <- predict(final_model, newdata = combined_test, type = "fitted")

#####2. 强制转换为数值型二分类变量
combined_test$y1 <- as.numeric(as.factor(combined_test$y1)) - 1

##########JZXFB+RPM+PJPCR+MYYZZTZH+DYXZ+ZJDPJT+CFYDB+LDH+RA         #####JZXFB+RPM+PJPCR+MYYZZTZH+DYXZ,+ZJDPJT+CFYDB+RA+LY
library(rmda)
model <- decision_curve(y1~predicted_prob,
                        data=combined_test11,
                        fitted.risk = TRUE,   # 声明已提供拟合风险值
                        thresholds = seq(0,1,by=.05), ##seq(0,.8,by=.05)
                        confidence.intervals = 0.95, ##95%置信区间
                        study.design = 'cohort',  ###case-control：病例对照组，cohort：队列研究
                        #population.prevalence = 0.20)
                        bootstraps =1000) #绘制DCA曲线

plot_decision_curve(model, curve.names =c("complex"), cost.benefit.axis=FALSE,col = c("red","orange","blue","pink","green","#7FFFD4","coral4","blueviolet","#EEC591","deeppink1","#1E90FF","hotpink4","#FF00FF") ,confidence.intervals=FALSE,standardize = FALSE) #不显示置信区间

plot_clinical_impact(model , population.size = 1000,
                     cost.benefit.axis = T, 
                     n.cost.benefits = 8,col = c('red','blue'),
                     confidence.intervals = T,
                     ylim = c(0,1000),
                     legend.position ='topright')

