add_executable(imgproc_tests test_main.c)
target_link_libraries(imgproc_tests PRIVATE imgproc)
add_test(NAME imgproc_tests COMMAND imgproc_tests)

add_executable(imgproc_golden_tests test_golden.c)
target_link_libraries(imgproc_golden_tests PRIVATE imgproc)
add_test(NAME imgproc_golden_tests COMMAND imgproc_golden_tests)
set_tests_properties(
	imgproc_tests
	imgproc_golden_tests
	PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
)
