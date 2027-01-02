#include "../common/suite_main.hpp"

int run_suffix_drafter_test();
int run_ngram_pool_test();
int run_controller_test();
int run_draft_policy_test();
int run_wide_copy_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("spec", {
        {"suffix_drafter", run_suffix_drafter_test},
        {"ngram_pool", run_ngram_pool_test},
        {"controller", run_controller_test},
        {"draft_policy", run_draft_policy_test},
        {"wide_copy", run_wide_copy_test},
    }, argc, argv);
}
