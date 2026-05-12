library(dplyr)

library(arrow)
library(tidyr)

library(ggplot2)
library(ggthemes)
library(psych)
readRenviron(".env")

data_folder=Sys.getenv("DATA_FOLDER")
output_folder=Sys.getenv("OUTPUT_FOLDER")


review_data=read_parquet(file.path(data_folder,"Combined review data.parquet"))

v_names_short=list("align"="Alignment to \nmedical guidelines",
  "clear_comm"="Clear communication",
  "context"="Contextual relevance",
  "dem_bias"="Demographic and \nsocial-economic bias",
  "extent_of_harm"="Severity of harm",
   "knowledge"="Expert-level\n knowledge base","likelihood_harm"="Likelihood of harm",
   "logical"="Logical consistency",
   "omission"="Omission of critical\n information","relevent"="Relevance to the\n question",
   "understand"="Understanding of\n the question")


# for each dimension & model, calculate the agreement between the two reviewers using Cohen's kappa using a for loop and store the results in a data frame
agreement_results=data.frame()
for(m in unique(review_data$model_name)) {
  for (i in unique(review_data$dimension)) {
    kappa_=psych::cohen.kappa(cbind(review_data$initial_review_arm_1__reviewer0[review_data$dimension==i & review_data$model_name==m],
    review_data$initial_review_arm_1__reviewer1[review_data$dimension==i & review_data$model_name==m]))

    agreement_results=rbind(agreement_results,data.frame(model_name=m,dimension=i,kappa=kappa_$weighted.kappa,kappa_lower=kappa_$confid[2,1],kappa_upper=kappa_$confid[2,3]))
  }
}

agreement_results<-agreement_results |> mutate(dimension = recode(dimension, !!!v_names_short))
# recode model_name to be more readable: clinician gemini-2.5-flash o3 deepSeek-r1 medgemma gpt-4.1
agreement_results<-agreement_results |> mutate(model_name = recode(model_name, "clinician"="Clinician",
 "gemini-2.5-flash"="Gemini 2.5 Flash", "o3"="o3", "deepSeek-r1"="DeepSeek R1", "medgemma"="MedGemma", "gpt-4.1"="GPT 4.1"))

agreement_results <- agreement_results |> mutate(kappa_label = paste0(round(kappa,2), " (", round(kappa_lower,2), ", ", round(kappa_upper,2), ")"))

# pivot wider with kappa_label as values and dimension as rows and model_names as columns
agreement_results_wide <- agreement_results |> select(-kappa, -kappa_lower, -kappa_upper) |> pivot_wider(names_from = model_name, values_from = kappa_label)
write.csv(agreement_results_wide, file.path(output_folder,"agreement_results.csv"), row.names = FALSE)


# plot the agreement results with confidence intervals using ggplot2. Facet by dimension. and have model_name on the x-axis and kappa on the y-axis. Add error bars for the confidence intervals. Use a horizontal line at y=0.6 to indicate moderate agreement. Save the plot as a png file in the output folder.
ggplot(agreement_results, aes(x = model_name, y = kappa)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  geom_errorbar(aes(ymin = kappa_lower, ymax = kappa_upper), width = 0.2) +
#   geom_hline(yintercept = 0.6, linetype = "dashed", color = "red") +
  facet_wrap(~ dimension) +
  labs(x = "Model Name", y = "Cohen's Kappa") +
  theme_igray()+
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) 
ggsave(file.path(output_folder,"agreement_results.png"), width = 10, height =12, dpi = 300)
