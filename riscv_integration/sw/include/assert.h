#ifndef _ASSERT_H
#define _ASSERT_H
void __assert_func(const char *, int, const char *, const char *);
#define assert(e) ((e) ? (void)0 : __assert_func(__FILE__, __LINE__, __func__, #e))
#endif
